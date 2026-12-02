"""Phase 1 : barge à glissières et approche dans le repère du pont mobile."""

from math import exp, sqrt
from xml.etree import ElementTree as ET

import gymnasium as gym
import mujoco
import numpy as np

from rocket_hugo.simulation.env import SCENE, RocketLandingEnv
from rocket_hugo.simulation.vertical import CONTROL_DT_S

MAX_BARGE_SPEED = 3.0
MAX_BARGE_ACCELERATION = 0.5
OU_THETA = 0.5
OU_SIGMA = 1.0


# Borne la norme du vecteur sans privilégier un axe.
def _bounded(vector, limit):
    norm = np.linalg.norm(vector)
    return vector * (limit / norm) if norm > limit else vector


# Réutilise les contacts de phase 0 et ajoute deux mesures de vitesse du pont.
class MovingBargeEnv(RocketLandingEnv):
    # Mémorise les indices des glissières indépendantes de celles de la fusée.
    def __init__(self):
        super().__init__()
        joints = [self.model.joint(name).id for name in ("barge_x", "barge_y")]
        self._barge_pos = self.model.jnt_qposadr[joints]
        self._barge_vel = self.model.jnt_dofadr[joints]
        self._target_velocity = np.zeros(2)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, shape=(21,), dtype=np.float32)

    # Rattache le pont, ses marquages et sa référence au corps mobile. La mer reste fixe.
    def _make_model(self):
        root = ET.parse(SCENE).getroot()
        root.set("model", "rocket_hugo_phase1")
        world = root.find("worldbody")
        self._configure_rocket(world.find("body[@name='rocket']"))
        barge = self._barge_body()
        for element in list(world):
            if element.get("name") in ("deck", "deck_center") or element.get("class") == "paint":
                world.remove(element)
                barge.append(element)
        # Le joint libre de la fusée reste en premier : qpos[:7] et qvel[:6].
        world.append(barge)
        return mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))

    def _configure_rocket(self, rocket):
        pass

    def _barge_body(self):
        return ET.parse(SCENE.with_name("barge.xml")).getroot()

    # Le départ normal garde une vitesse nulle. L'exercice demande explicitement une barge en mouvement.
    def reset(self, *, seed=None, options=None):
        self._target_velocity[:] = 0.0
        self._practice_deck_start = bool((options or {}).get("moving_deck_start"))
        return super().reset(seed=seed, options=options)

    # Tire une vitesse de barge et conserve la vitesse relative de la fusée échantillonnée par le scénario.
    def _sample_start(self):
        super()._sample_start()
        if self._practice_deck_start:
            angle = self.np_random.uniform(0.0, 2 * np.pi)
            speed = self.np_random.uniform(0.5, 1.5)
            velocity = speed * np.array((np.cos(angle), np.sin(angle)))
            self.data.qvel[self._barge_vel] = velocity
            self.data.qvel[:2] += velocity
            self._target_velocity[:] = velocity

    # Échantillonne exactement la transition OU sur 50 ms, puis borne sa vitesse cible.
    def _begin_decision(self):
        decay = exp(-OU_THETA * CONTROL_DT_S)
        noise_std = OU_SIGMA * sqrt((1 - decay**2) / (2 * OU_THETA))
        target = decay * self._target_velocity + noise_std * self.np_random.standard_normal(2)
        self._target_velocity = _bounded(target, MAX_BARGE_SPEED)

    # Le solveur voit la vitesse des glissières pendant le contact. La trajectoire du pont
    # est prescrite : les forces de la fusée agissent sur ses pieds sans dévier la barge.
    def _advance_physics(self):
        position = self.data.qpos[self._barge_pos]
        velocity = self.data.qvel[self._barge_vel]
        dt = self.model.opt.timestep
        super()._advance_physics()
        self.data.qpos[self._barge_pos] = position + dt * velocity
        change = _bounded(self._target_velocity - velocity, dt * MAX_BARGE_ACCELERATION)
        self.data.qvel[self._barge_vel] = velocity + change

    # Soustrait la vitesse du pont de celle mesurée au point de la fusée.
    def _velocity_over_deck(self, point):
        velocity = self._velocity_at(point)
        velocity[:2] -= self.data.qvel[self._barge_vel]
        return velocity

    # Ajoute les deux composantes horizontales mesurables, normalisées à 3 m/s.
    def _observation(self, feet):
        base = super()._observation(feet)
        velocity = self.data.qvel[self._barge_vel] / MAX_BARGE_SPEED
        return np.concatenate((base, velocity), dtype=np.float32)

    # Expose la dérive présente pour le visualiseur et les mesures de reproduction.
    def _info(self, outcome):
        return {
            **super()._info(outcome),
            "barge_xy_m": self.data.qpos[self._barge_pos].tolist(),
            "barge_velocity_m_s": self.data.qvel[self._barge_vel].tolist(),
        }
