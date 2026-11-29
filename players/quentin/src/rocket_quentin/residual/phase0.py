"""Contrôle résiduel sur la scène de Quentin, d'après le protocole d'Hugo (e8d302e)."""

from math import exp, hypot

import gymnasium as gym
import mujoco
import numpy as np

from rocket_quentin.common.env import ACTION_SIZES, LEG_NAMES, OBSERVATION_SIZES, RocketLandingEnv
from rocket_quentin.common.wind import RCS_TORQUE_LIMITS
from rocket_quentin.pilot.pilot_lateral import lateral_action
from rocket_quentin.pilot.reference import reference_action

DEVELOPMENT_SEEDS = range(7200, 7220)
RESIDUAL_SCALE = np.array([0.12, 0.22, 0.22])
PHASE4_RESIDUAL_SCALE = np.array([*RESIDUAL_SCALE, 0.22, 0.22, 0.22])


class ResidualPhase0(gym.Wrapper):
    """Expose l'interface résiduelle de phase 0 ou de phase 4."""

    def __init__(self, direct_share: float = 0.0, *, phase: int = 0, policy_phase: int = 0):
        if not 0.0 <= direct_share <= 1.0:
            raise ValueError("La part de commande directe doit être comprise entre 0 et 1.")
        if policy_phase not in (0, 4):
            raise ValueError("La politique doit utiliser l’interface de phase 0 ou 4.")
        if phase == 4 and policy_phase == 0 and direct_share == 1.0:
            raise ValueError("La politique de phase 0 ne commande pas le RCS de phase 4.")
        env = RocketLandingEnv(phase=phase)
        super().__init__(env)
        self.direct_share = direct_share
        self.phase = phase
        self.policy_phase = policy_phase
        self.residual_scale = PHASE4_RESIDUAL_SCALE if policy_phase == 4 else RESIDUAL_SCALE
        self.action_space = gym.spaces.Box(-1.0, 1.0, shape=(ACTION_SIZES[policy_phase],), dtype=np.float32)
        self.observation_space = gym.spaces.Box(
            -np.inf, np.inf, shape=(OBSERVATION_SIZES[policy_phase],), dtype=np.float32
        )

        # Le point central à hauteur des pieds joue le rôle du site « base » d'Hugo.
        leg = env.model.geom(LEG_NAMES[0])
        rotation = np.empty(9)
        mujoco.mju_quat2Mat(rotation, leg.quat)
        self.base_z = float(leg.pos[2] - abs(rotation[8]) * leg.size[1] - leg.size[0])
        deck = env.model.geom("deck")
        self.deck_height = float(deck.pos[2] + deck.size[2])
        self.deck_half_height = float(deck.size[2])
        self.deck = env.data.geom("deck")
        self.body = env.data.body("rocket")

    def _network_observation(self) -> np.ndarray:
        state = self.pilot_observation
        body_x, body_z = state[9:12], state[12:15]
        body_to_world = np.column_stack((body_x, np.cross(body_z, body_x), body_z))
        lever = self.base_z * body_z
        position = np.array([*state[:2], self.body.xpos[2] - self.deck_height]) + lever
        velocity = state[3:6] + np.cross(body_to_world @ state[6:9], lever)
        if self.phase >= 3:
            normal = self.deck.xmat.reshape(3, 3)[:, 2]
            deck_top = self.deck.xpos + self.deck_half_height * normal
            offset = self.body.xpos + lever - deck_top
            position = np.array([*offset[:2], offset @ normal / normal[2]])
            # Notre observation native exprime déjà la vitesse verticale relative au pont à l'aplomb du corps.
            velocity[2] -= np.cross(state[21:24], lever)[2]
        state_parts = [position / 100, velocity / 20, body_x, body_z, state[6:9] / 2]
        if self.policy_phase == 4:
            state_parts.extend(
                [
                    state[15:17] / 20 if self.phase >= 1 else (0, 0),
                    state[17:18] / 80 if self.phase >= 2 else (0,),
                    state[18:21] if self.phase >= 3 else (0, 0, 1),
                    state[21:24] / 2 if self.phase >= 3 else (0, 0, 0),
                    state[24:25] / 20 if self.phase >= 3 else (0,),
                    state[25:27] / 20 if self.phase >= 4 else (0, 0),
                ]
            )
        return np.concatenate((*state_parts, state[-4:])).astype(np.float32)

    def reset(self, **kwargs):
        self.pilot_observation, info = self.env.reset(**kwargs)
        return self._network_observation(), info

    def step(self, action):
        action = np.asarray(action)
        if action.shape != self.action_space.shape:
            raise ValueError(f"Forme d'action attendue : {self.action_space.shape}.")
        action = action[: self.env.action_space.shape[0]]
        command = action
        delta = None
        if self.direct_share < 1.0:
            if self.phase == 0:
                command = np.asarray(lateral_action(self.pilot_observation), dtype=np.float64)
            else:
                command = np.asarray(reference_action(self.pilot_observation, self.phase), dtype=np.float64)
            controlled = command[: len(action)]
            base = controlled.copy()
            residual = np.clip(base + self.residual_scale[: len(action)] * action, -1.0, 1.0)
            if base[0] == -1.0:
                residual[:3] = base[:3]
            controlled[:] = (1 - self.direct_share) * residual + self.direct_share * action
            delta = controlled - base

        self.pilot_observation, reward, terminated, truncated, info = self.env.step(command)
        observation = self._network_observation()
        distance = 100 * hypot(*observation[:2])
        if truncated:
            reward = -25.0
        reward -= 0.015 + 0.001 * min(distance, 30.0)
        if info["outcome"] == "landed":
            reward += 10 * exp(-distance) - 2 * abs(info.get("impact_speed_m_s", 0.0))
        info["distance_to_center_m"] = distance
        info["correction_norm"] = float(np.linalg.norm(delta)) if delta is not None else None
        if self.phase == self.policy_phase == 4 and delta is not None:
            info["abs_rcs_delta_nm"] = (np.abs(delta[3:]) * RCS_TORQUE_LIMITS).tolist()
        return observation, reward, terminated, truncated, info
