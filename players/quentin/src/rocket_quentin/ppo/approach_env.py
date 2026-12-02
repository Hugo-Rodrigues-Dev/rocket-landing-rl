"""Entraînement direct avec guidage dans la récompense et repère de cap."""

from math import atan2, cos, hypot, log1p, sin

import gymnasium as gym
import numpy as np

from rocket_quentin.common.env import RocketLandingEnv

CONTROL_INTERVAL_S = 0.1
GAMMA = 0.998
BAND_WIDTH = 0.1
OBSERVATION_SIZE = 24
EASY_START = {
    "altitude_m": (2.0, 6.0),
    "offset_radius_m": 1.0,
    "vertical_speed_m_s": (-1.5, -0.5),
    "horizontal_speed_m_s": 0.2,
    "max_tilt_deg": 1.0,
}


def reference_velocity(position: np.ndarray) -> np.ndarray:
    """Vitesse relative visée en mètres par seconde pour le calcul du score."""
    x, y, height = position
    radius = hypot(x, y)
    clearance = height - 1.5 * max(0.0, radius - 2.0)
    # En dehors du cône, on ralentit jusqu'au vol stationnaire.
    descent = min(15.0, max(0.0, 0.6 + 0.25 * min(0.0, clearance), 0.25 * clearance))
    horizontal_gain = min(0.3, 6.0 / max(radius, 1e-6))
    return np.array([-horizontal_gain * x, -horizontal_gain * y, -descent])


def heading_observation(raw: np.ndarray, remaining: float, target: np.ndarray) -> np.ndarray:
    heading = atan2(raw[10], raw[9])
    c, s = cos(heading), sin(heading)
    rotation = np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])
    return np.concatenate(
        (
            rotation @ raw[:3] / 100,
            rotation @ raw[3:6] / 20,
            rotation @ raw[9:12],
            rotation @ raw[12:15],
            raw[6:9] / 2,
            [log1p(max(0.0, raw[2])) / 5],
            rotation @ (raw[3:6] - target) / 20,
            raw[-4:],
            [remaining],
        )
    ).astype(np.float32)


def approach_score(raw: np.ndarray, target: np.ndarray) -> float:
    tilt = np.arccos(np.clip(raw[14], -1, 1))
    return float(
        -np.linalg.norm(raw[3:6] - target)
        - 0.2 * np.linalg.norm(raw[:3])
        - 10 * tilt
        - 5 * np.linalg.norm(raw[6:9])
        + 2.5 * raw[-4:].sum()
    )


class ApproachEnv(RocketLandingEnv):
    """Réutilise la scène de Quentin. Les trois commandes vont directement au moteur."""

    easy_start = EASY_START
    curriculum_power = 1

    def __init__(self, start_difficulty=1.0, *, mixed=False):
        super().__init__(start_difficulty, phase=0, decision_interval=CONTROL_INTERVAL_S)
        self.mixed = mixed
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, shape=(OBSERVATION_SIZE,), dtype=np.float32)

    def _choose_difficulty(self):
        upper = self.start_difficulty
        if not self.mixed or upper == 0:
            return upper
        top_band = self.np_random.random() < 0.5
        if upper == 1 and top_band:
            return upper
        lower = max(0.0, upper - BAND_WIDTH) if top_band else 0.0
        return float(self.np_random.uniform(lower, upper))

    def reset(self, **kwargs):
        self.episode_ceiling = self.start_difficulty
        raw, info = super().reset(**kwargs)
        target = reference_velocity(raw[:3])
        self.previous_score = approach_score(raw, target)
        return heading_observation(raw, 1.0, target), info

    def step(self, action):
        raw, reward, terminated, truncated, info = super().step(action)
        target = reference_velocity(raw[:3])
        score = approach_score(raw, target)
        reward += GAMMA * score - self.previous_score
        self.previous_score = score
        distance = hypot(*raw[:2])
        info["distance_to_center_m"] = distance
        if terminated or truncated:
            info["start_ceiling"] = self.episode_ceiling
        if info["outcome"] == "landed":
            reward += 50 * max(0.0, 1 - distance / 7.5)
        elif info["outcome"] == "hard_landing":
            reward += max(0.0, 50 - 10 * max(0.0, info["impact_speed_m_s"] - 2))
        elif truncated:
            reward -= 100
        if "impact_speed_m_s" in info:
            reward -= 0.15 * (float(np.clip(action[0], -1, 1)) + 1) / 2
        remaining = max(0, 1 - self.data.time / 30)
        return heading_observation(raw, remaining, target), float(reward), terminated, truncated, info
