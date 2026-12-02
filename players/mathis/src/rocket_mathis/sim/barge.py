"""La barge : elle dérive (phase 1), monte, descend et bascule avec les vagues (phase 3).

Son mouvement est imposé à chaque décision par ses cinq actionneurs (glissières x et y, montée,
roulis, tangage : scene.xml), avec les forces de sa matrice de masse entière.
"""

import math

import mujoco
import numpy as np

from rocket_mathis.sim.scene import DECK_HALF


def clip_norm(v: np.ndarray, max_norm: float) -> np.ndarray:
    norm = np.linalg.norm(v)
    return v * (max_norm / norm) if norm > max_norm else v


class Barge:
    def __init__(self, model: mujoco.MjModel):
        m = model
        self.body = m.body("barge").id
        self.target_site = m.site("cible").id  # centre de la surface du pont
        first = m.jnt_dofadr[m.joint("barge_x").id]
        self.drift_dofs = slice(first, first + 2)  # glissières x et y
        self.dofs = slice(first, first + 5)  # puis montée, roulis, tangage
        first = m.actuator("barge_x").id
        self.actuators = slice(first, first + 5)
        heave = m.joint("barge_z").id
        self.wave_qpos = slice(m.jnt_qposadr[heave], m.jnt_qposadr[heave] + 3)
        self.wave_dofs = slice(m.jnt_dofadr[heave], m.jnt_dofadr[heave] + 3)
        self.stiffness = m.jnt_stiffness[heave : heave + 3].copy()  # flottaison (scene.xml)
        self.damping = m.dof_damping[self.wave_dofs].copy()
        self.roll_joint, self.pitch_joint = m.joint("barge_roulis").id, m.joint("barge_tangage").id
        self._full_mass = np.zeros((m.nv, m.nv))
        self.velocity = np.zeros(2)  # vitesse horizontale commandée (m/s)
        self.target = np.zeros(2)  # vitesse visée (Ornstein-Uhlenbeck)
        self.waves = np.zeros((3, 3))  # par axe (montée, roulis, tangage) : amplitude, pulsation, phase
        self.deck_margin = 0.0  # de combien le pont peut dépasser sa hauteur au repos (m)

    # ------------------------------------------------------------------ départ

    def reset(self, config, rng: np.random.Generator, qpos: np.ndarray, qvel: np.ndarray) -> None:
        """Tire la dérive et les vagues de l'épisode, et écrit l'état de départ dans qpos et qvel."""
        c = config
        self.velocity = np.zeros(2)  # barge au centre (qpos des glissières à 0)
        if c.has_drift:
            std = c.barge.sigma / np.sqrt(2 * c.barge.theta)  # loi stationnaire du processus
            self.velocity = clip_norm(rng.normal(0, std, size=2), c.barge.max_speed)
        self.target = self.velocity.copy()
        qvel[self.drift_dofs] = self.velocity
        self.waves[:] = 0.0
        self.deck_margin = 0.0
        if c.has_waves:
            tilt = np.radians(c.waves.tilt_deg)
            periods = [c.waves.heave_period, *rng.uniform(*c.waves.tilt_period, size=2)]
            self.waves[:, 0] = (c.waves.heave, tilt, tilt)
            self.waves[:, 1] = 2 * np.pi / np.array(periods)
            self.waves[:, 2] = rng.uniform(0, 2 * np.pi, size=3)
            self.deck_margin = c.waves.heave + DECK_HALF * math.sqrt(2) * math.sin(tilt)  # coin du pont
        qpos[self.wave_qpos], qvel[self.wave_dofs], _ = self.wave_motion(0.0)

    @property
    def moving_deck(self) -> bool:
        """Vrai si le pont monte, descend ou bascule (phase 3)."""
        return bool(self.waves[0, 0] or self.waves[1, 0])

    # ------------------------------------------------------------------ mouvement

    def update_target(self, config, rng: np.random.Generator, dt: float) -> None:
        """Vitesse visée : processus d'Ornstein-Uhlenbeck, tiré une fois par décision (phase 1)."""
        c = config
        if c.has_drift:
            noise = rng.normal(size=2)
            v = self.target - c.barge.theta * self.target * dt + c.barge.sigma * np.sqrt(dt) * noise
            self.target = clip_norm(v, c.barge.max_speed)

    def wave_motion(self, t: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Position, vitesse et accélération des vagues (montée, roulis, tangage) à t."""
        amplitude, omega, phase = self.waves.T
        angle = omega * t + phase
        return (
            amplitude * np.sin(angle),
            amplitude * omega * np.cos(angle),
            -amplitude * omega**2 * np.sin(angle),
        )

    def command(self, config, model: mujoco.MjModel, data: mujoco.MjData, dt: float) -> None:
        """Mouvement de la barge pendant la décision (durée dt), par ses cinq actionneurs.

        - Dérive (phase 1) : la barge rejoint la vitesse visée avec une accélération limitée,
          constante pendant la décision. Sa vitesse horizontale est réimposée à chaque décision :
          la fusée qui se pose ne doit pas pousser la barge.
        - Vagues (phase 3) : accélération du milieu de la décision, plus de quoi tenir contre le
          rappel de la flottaison (raideur et amortissement de scene.xml). Ce rappel ramène lui-même
          le pont vers la vague s'il s'en écarte, par exemple sous le poids de la fusée posée
          (quelques mm, comme un vrai navire). On ne réimpose jamais leur position : un saut de
          quelques mm sous une fusée posée la ferait rebondir. Avant la phase 3, la vague est nulle.

        Les forces viennent de la matrice de masse de la barge entière : son centre de masse est
        1 m sous le pivot du roulis et du tangage, la faire basculer la pousse aussi sur le côté.
        Axe par axe, le tangage suivait la vague à 4 % près seulement.
        """
        dv = clip_norm(self.target - self.velocity, config.barge.max_accel * dt)
        data.qvel[self.drift_dofs] = self.velocity
        self.velocity = self.velocity + dv
        position, velocity, acceleration = self.wave_motion(data.time + dt / 2)
        mujoco.mj_fullM(model, data, self._full_mass)
        mass = self._full_mass[self.dofs, self.dofs]
        force = mass @ np.concatenate([dv / dt, acceleration])
        force[2:] += self.stiffness * position + self.damping * velocity
        data.ctrl[self.actuators] = force

    # ------------------------------------------------------------------ mesures

    def deck_center(self, data: mujoco.MjData) -> np.ndarray:
        """Centre de la surface du pont, dans le monde (il monte, descend et bascule en phase 3)."""
        return data.site_xpos[self.target_site]

    def rotation(self, data: mujoco.MjData) -> np.ndarray:
        return data.xmat[self.body].reshape(3, 3)

    def angular_velocity(self, data: mujoco.MjData) -> np.ndarray:
        """Vitesse angulaire du pont dans le monde : roulis autour de x, puis tangage autour de
        l'axe y déjà tourné par le roulis (articulations appliquées dans l'ordre)."""
        roll, pitch = data.qvel[self.wave_dofs][1:]
        return roll * data.xaxis[self.roll_joint] + pitch * data.xaxis[self.pitch_joint]

    def heave_velocity(self, data: mujoco.MjData) -> float:
        return data.qvel[self.wave_dofs.start]
