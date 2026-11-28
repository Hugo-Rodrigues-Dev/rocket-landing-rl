"""Adapte la phase 0 de Quentin au protocole résiduel d'Hugo (e8d302e)."""

from math import exp, hypot

import gymnasium as gym
import mujoco
import numpy as np

from rocket_quentin.common.env import LEG_NAMES, RocketLandingEnv
from rocket_quentin.pilot.pilot_lateral import lateral_action

DEVELOPMENT_SEEDS = range(7200, 7220)
RESIDUAL_SCALE = np.array([0.12, 0.22, 0.22])


class ResidualPhase0(gym.Wrapper):
    def __init__(self):
        env = RocketLandingEnv(phase=0)
        super().__init__(env)

        # Le point central à hauteur des pieds joue le rôle du site « base » d'Hugo.
        leg = env.model.geom(LEG_NAMES[0])
        rotation = np.empty(9)
        mujoco.mju_quat2Mat(rotation, leg.quat)
        self.base_z = float(leg.pos[2] - abs(rotation[8]) * leg.size[1] - leg.size[0])
        deck = env.model.geom("deck")
        self.deck_height = float(deck.pos[2] + deck.size[2])
        self.body = env.data.body("rocket")

    def _network_observation(self) -> np.ndarray:
        state = self.pilot_observation
        body_x, body_z = state[9:12], state[12:15]
        body_to_world = np.column_stack((body_x, np.cross(body_z, body_x), body_z))
        lever = self.base_z * body_z
        position = np.array([*state[:2], self.body.xpos[2] - self.deck_height]) + lever
        velocity = state[3:6] + np.cross(body_to_world @ state[6:9], lever)
        return np.concatenate(
            (position / 100, velocity / 20, body_x, body_z, state[6:9] / 2, state[-4:])
        ).astype(np.float32)

    def reset(self, **kwargs):
        self.pilot_observation, info = self.env.reset(**kwargs)
        return self._network_observation(), info

    def step(self, action):
        base_action = np.asarray(lateral_action(self.pilot_observation))
        command = base_action
        if base_action[0] != -1.0:
            command = np.clip(base_action + RESIDUAL_SCALE * action, -1.0, 1.0)

        self.pilot_observation, reward, terminated, truncated, info = self.env.step(command)
        observation = self._network_observation()
        distance = 100 * hypot(*observation[:2])
        if truncated:
            reward = -25.0
        reward -= 0.015 + 0.001 * min(distance, 30.0)
        if info["outcome"] == "landed":
            reward += 10 * exp(-distance) - 2 * abs(info.get("impact_speed_m_s", 0.0))
        info["distance_to_center_m"] = distance
        info["correction_norm"] = float(np.linalg.norm(command - base_action))
        return observation, reward, terminated, truncated, info
