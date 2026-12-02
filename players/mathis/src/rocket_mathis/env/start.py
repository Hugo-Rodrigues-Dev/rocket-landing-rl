"""Départ tiré au hasard à chaque épisode (contrat) : altitude, décalage, vitesses, inclinaison."""

import mujoco
import numpy as np

from rocket_mathis.env.config import EnvConfig
from rocket_mathis.sim.scene import BASE_DEPTH, DECK_TOP_Z


def uniform_disk(rng: np.random.Generator, radius: float) -> np.ndarray:
    r = radius * np.sqrt(rng.uniform())
    angle = rng.uniform(0, 2 * np.pi)
    return r * np.array([np.cos(angle), np.sin(angle)])


def sample_start(config: EnvConfig, rng: np.random.Generator, qpos: np.ndarray, qvel: np.ndarray) -> None:
    """Écrit la pose et la vitesse de départ de la fusée dans qpos[:7] et qvel[:6]."""
    c = config
    tilt = np.radians(rng.uniform(0, c.start.max_tilt_deg))
    heading, roll = rng.uniform(0, 2 * np.pi, size=2)
    q_roll = np.array([np.cos(roll / 2), 0, 0, np.sin(roll / 2)])
    axis = np.array([np.cos(heading), np.sin(heading), 0.0])
    q_tilt = np.concatenate([[np.cos(tilt / 2)], np.sin(tilt / 2) * axis])
    quat = np.zeros(4)
    mujoco.mju_mulQuat(quat, q_tilt, q_roll)
    rot = np.zeros(9)
    mujoco.mju_quat2Mat(rot, quat)

    base = np.zeros(3)
    base[:2] = uniform_disk(rng, c.start.offset_radius)
    base[2] = DECK_TOP_Z + rng.uniform(*c.start.altitude)
    qpos[:3] = base + rot.reshape(3, 3)[:, 2] * BASE_DEPTH
    qpos[3:7] = quat

    qvel[:2] = uniform_disk(rng, c.start.horizontal_speed)
    qvel[2] = rng.uniform(*c.start.vertical_speed)
    qvel[3:5] = rng.uniform(-c.start.max_angular_speed, c.start.max_angular_speed, size=2)
