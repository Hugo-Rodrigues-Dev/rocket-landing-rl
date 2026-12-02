"""Ce que mesure l'agent, par rapport au pont : position, vitesse, inclinaison, contacts."""

import math

import mujoco
import numpy as np

from rocket_mathis.sim.barge import Barge
from rocket_mathis.sim.rocket import Rocket
from rocket_mathis.sim.scene import DECK_HALF, DECK_TOP_Z

MAX_ACCEL = 40.0  # borne de l'accélération de la fusée (m/s²) : poussée max à vide + g, avec marge


class Sensors:
    def __init__(self, model: mujoco.MjModel, rocket: Rocket, barge: Barge):
        self.model, self.rocket, self.barge = model, rocket, barge
        self.deck = model.geom("pont").id
        self.sea = model.geom("mer").id
        self._buf = np.zeros((3, 3))  # tampons de relative_velocity

    def relative_position(self, data: mujoco.MjData) -> np.ndarray:
        """Bas des pieds − centre du pont (m), dans le monde."""
        return data.site_xpos[self.rocket.base] - self.barge.deck_center(data)

    def relative_velocity(self, data: mujoco.MjData) -> np.ndarray:
        """Vitesse du bas des pieds par rapport au point du pont juste en dessous (fonctions C de
        MuJoCo : np.cross est lent). Le pont glisse, monte et descend, et tourne autour de son centre."""
        body = self.rocket.body
        omega_world, lever, spin = self._buf
        mujoco.mju_mulMatVec(omega_world, data.xmat[body].reshape(3, 3), data.qvel[3:6])
        mujoco.mju_sub3(lever, data.site_xpos[self.rocket.base], data.xpos[body])
        mujoco.mju_cross(spin, omega_world, lever)
        v = data.qvel[:3] + spin
        v[:2] -= data.qvel[self.barge.drift_dofs]
        if self.barge.moving_deck:
            v[2] -= self.barge.heave_velocity(data)
            mujoco.mju_cross(spin, self.barge.angular_velocity(data), self.deck_point_below(data))
            v -= spin
        return v

    def deck_point_below(self, data: mujoco.MjData) -> np.ndarray:
        """Point du pont le plus proche sous la fusée, depuis le centre du pont (monde) : la
        projection du bas des pieds sur le plan du pont, ramenée sur le pont. La vitesse relative se
        mesure par rapport à ce point. Prolonger la rotation du pont jusqu'à la fusée ferait croire,
        à 100 m de haut, à un mouvement de 5 m/s pour une bascule de 0,055 rad/s."""
        rot = self.barge.rotation(data)
        local = rot.T @ (data.site_xpos[self.rocket.base] - self.barge.deck_center(data))
        local[:2] = np.clip(local[:2], -DECK_HALF, DECK_HALF)
        local[2] = 0.0
        return rot @ local

    def deck_relative(self, data: mujoco.MjData) -> tuple[float, float]:
        """(inclinaison de la fusée par rapport à la normale du pont en rad, norme de sa vitesse
        angulaire par rapport au pont en rad/s)."""
        rocket = data.xmat[self.rocket.body].reshape(3, 3)
        normal = self.barge.rotation(data)[:, 2]
        tilt = math.acos(min(1.0, max(-1.0, float(rocket[:, 2] @ normal))))
        omega = rocket @ data.qvel[3:6] - self.barge.angular_velocity(data)
        return tilt, float(np.linalg.norm(omega))

    def feet_on_deck(self, data: mujoco.MjData) -> np.ndarray:
        """Capteur de pied : le bas du pied est à moins de 1 cm du pont, au-dessus du pont.

        Un test de contact strict ne suffit pas : posée bien droite, une fusée à 4 pieds peut
        reposer sur 3 pieds avec le quatrième à 2 mm, et ne serait jamais déclarée « posée ».
        """
        feet, body = self.rocket.feet, self.barge.body
        rel = (data.geom_xpos[feet] - data.xpos[body]) @ self.barge.rotation(data)  # repère barge
        bottom = rel[:, 2] - self.model.geom_size[feet, 0] - DECK_TOP_Z
        over_deck = np.abs(rel[:, :2]).max(axis=1) <= DECK_HALF
        return over_deck & (bottom < 0.01)

    def contacts(self, data: mujoco.MjData) -> tuple[np.ndarray, bool, bool]:
        """(pieds sur le pont [4], crash, à l'eau) d'après les contacts du pas courant.

        Appelée à chaque sous-pas une fois la fusée posée : écrite pour aller vite (paires d'entiers
        Python, tables précalculées). L'ancienne version, avec un ensemble construit par contact,
        prenait plus de la moitié du temps d'une évaluation.
        """
        feet, crash, water = [False] * 4, False, False
        deck, sea = self.deck, self.sea
        for g1, g2 in data.contact.geom.tolist():
            if g1 == deck or g1 == sea:
                ground, other = g1, g2
            elif g2 == deck or g2 == sea:
                ground, other = g2, g1
            else:
                continue
            foot = self.rocket.foot_of.get(other)
            if foot is None:
                crash |= other in self.rocket.hull_set
            elif ground == deck:
                feet[foot] = True
            else:
                water = True
        return np.array(feet), crash, water

    def far_from_deck(self, data: mujoco.MjData, dt: float) -> bool:
        """Vrai si aucun contact n'est possible avant dt, ni la vitesse d'impact à mesurer : la fusée
        reste plus haut que 1 m au-dessus du pont (vagues comprises) même en accélérant au maximum."""
        travel = (abs(data.qvel[2]) + MAX_ACCEL * dt) * dt
        height = data.xpos[self.rocket.body, 2] - self.rocket.reach - travel
        return height > DECK_TOP_Z + self.barge.deck_margin + 1.0
