"""Phase 4 : vent horizontal, rafales bornées et traînée dans l'air relatif."""

from math import cos, sin, sqrt, tau

import gymnasium as gym
import numpy as np

from rocket_hugo.phase1_env import _bounded
from rocket_hugo.phase3_env import WaveBargeEnv
from rocket_hugo.vertical import CONTROL_DT_S

DRAG_FACTOR = 0.5 * 1.225 * 1.0 * 10.0
MAX_MEAN_WIND_M_S = 8.0
MAX_GUST_M_S = 3.0


class WindBargeEnv(WaveBargeEnv):
    def __init__(self):
        super().__init__()
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, shape=(29,), dtype=np.float32)

    def _initialize_disturbance(self, rng):
        self._wind_rng = rng
        direction = rng.uniform(0, tau)
        self._mean_wind = rng.uniform(0, MAX_MEAN_WIND_M_S) * np.array((cos(direction), sin(direction)))
        self._gust = np.zeros(2)
        self._wind = np.array((*self._mean_wind, 0.0))

    def _begin_decision(self):
        super()._begin_decision()
        gust = (1 - CONTROL_DT_S) * self._gust + 1.5 * sqrt(CONTROL_DT_S) * self._wind_rng.standard_normal(2)
        self._gust = _bounded(gust, MAX_GUST_M_S)
        self._wind[:2] = self._mean_wind + self._gust

    def _apply_force(self, local_force):
        super()._apply_force(local_force)
        airspeed = self.data.qvel[:3] - self._wind
        self.data.xfrc_applied[self._rocket, :3] -= DRAG_FACTOR * np.linalg.norm(airspeed) * airspeed

    def _observation(self, feet):
        wind = self._wind[:2] / (MAX_MEAN_WIND_M_S + MAX_GUST_M_S)
        return np.concatenate((super()._observation(feet), wind), dtype=np.float32)

    def _info(self, outcome):
        return {**super()._info(outcome), "wind_xy_m_s": self._wind[:2].tolist()}
