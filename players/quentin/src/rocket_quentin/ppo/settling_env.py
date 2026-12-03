"""Observations du PPO grouped et curriculum de stabilisation sur la scène commune."""

from dataclasses import dataclass
from math import atan2, copysign, cos, log1p, sin

import mujoco
import numpy as np
from gymnasium import spaces

from rocket_mathis.env import EnvConfig
from rocket_mathis.env.observation import LAYOUTS
from rocket_mathis.env.observation.v1 import LOG_ALTITUDE_SCALE
from rocket_quentin.common.env import RocketLandingEnv

BASE_OBSERVATIONS = 26  # observation v1 des phases 0 et 1
OBS_SCALES = LAYOUTS["v1"].scales(BASE_OBSERVATIONS)
DECK_OBSERVATIONS = 15
WIND_OBSERVATIONS = 2
GAMMA = EnvConfig().reward.gamma
MUJOCO_STATE = mujoco.mjtState.mjSTATE_INTEGRATION


@dataclass(frozen=True)
class ApproachState:
    simulation: np.ndarray
    decisions: int
    fuel: float
    barge_target: np.ndarray
    wave_frequency: np.ndarray
    wave_phase: np.ndarray
    wind_mean: np.ndarray | None
    wind_gust: np.ndarray | None
    thrust_force: np.ndarray


class SettlingEnv(RocketLandingEnv):
    """La physique et les conditions de fin proviennent de RocketLandingEnv."""

    def __init__(
        self,
        phase,
        *,
        context=True,
        starts=(),
        approach_share=0.0,
        shaping=False,
        deck_frame=False,
        wave_scale=1.0,
        control_interval=None,
    ):
        if starts and phase < 3:
            raise ValueError("Le rejeu des états d’approche couvre les phases 3 et 4.")
        self.guidance = EnvConfig()
        super().__init__(phase=phase, decision_interval=control_interval or self.guidance.control_dt)
        self.context = context
        self.starts = starts
        self.approach_share = approach_share
        self.shaping = shaping
        self.deck_frame = deck_frame
        if self._waves is not None:
            self._waves.amplitude *= wave_scale
        extras = DECK_OBSERVATIONS + (WIND_OBSERVATIONS if phase == 4 else 0) if context else 0
        self.observation_space = spaces.Box(-np.inf, np.inf, (BASE_OBSERVATIONS + extras,), dtype=np.float32)
        leg = self._legs[0]
        axes = np.empty(9)
        mujoco.mju_quat2Mat(axes, self.model.geom_quat[leg])
        radius, half = self.model.geom_size[leg, :2]
        leg_z = self.model.geom_pos[leg, 2]
        if self.model.geom_bodyid[leg] != self._rocket.id:
            mujoco.mj_kinematics(self.model, self.data)
            leg_z = self.data.geom_xpos[leg, 2] - self._rocket.xpos[2]
        self.base_depth = -leg_z + abs(axes[8]) * half + radius
        self._leg_sizes = self.model.geom_size[self._legs, :2].T.copy()
        self._state_size = mujoco.mj_stateSize(self.model, MUJOCO_STATE)

    def reset(self, *, seed=None, options=None):
        obs, info = super().reset(seed=seed, options=options)
        if self.starts and self.np_random.random() < self.approach_share:
            start = self.starts[self.np_random.integers(len(self.starts))]
            self._restore_approach(start)
            obs = self._observation(self._contacts)
            info["fuel_remaining_kg"] = self._fuel.remaining_kg
        return obs, info

    def capture_approach(self):
        state = np.empty(self._state_size)
        mujoco.mj_getState(self.model, self.data, state, MUJOCO_STATE)
        wind = self._wind
        return ApproachState(
            state,
            self._decisions,
            self._fuel.remaining_kg,
            self._barge.target_velocity.copy(),
            self._waves.frequency.copy(),
            self._waves.phase.copy(),
            wind.mean.copy() if wind is not None else None,
            wind.gust.copy() if wind is not None else None,
            self.thrust_force.copy(),
        )

    def _restore_approach(self, start):
        self._fuel._set_remaining(start.fuel)
        mujoco.mj_setState(self.model, self.data, start.simulation, MUJOCO_STATE)
        self.thrust_force[:] = start.thrust_force
        self._decisions = start.decisions
        self._barge.target_velocity[:] = start.barge_target
        self._waves.frequency[:] = start.wave_frequency
        self._waves.phase[:] = start.wave_phase
        if self._wind is not None:
            self._wind.mean[:] = start.wind_mean
            self._wind.gust[:] = start.wind_gust
            self._wind.velocity[:2] = self._wind.mean + self._wind.gust
        mujoco.mj_forward(self.model, self.data)

    def _feet_near_deck(self):
        deck = self._deck_geom.xmat.reshape(3, 3)
        axes = self.data.geom_xmat[self._legs].reshape(-1, 3, 3)[:, :, 2] @ deck
        radii, lengths = self._leg_sizes
        deck_top = self._deck_geom.xpos + deck[:, 2] * self.model.geom_size[self._deck_id, 2]
        centers = (self.data.geom_xpos[self._legs] - deck_top) @ deck
        tips = centers - (np.sign(axes[:, 2]) * lengths)[:, None] * axes
        return (np.abs(tips[:, :2]) <= self._deck_half_size).all(axis=1) & (tips[:, 2] - radii < 0.01)

    def _observation(self, contacts):
        rocket = self._rocket.xmat.reshape(3, 3)
        deck = self._deck_geom.xmat.reshape(3, 3)
        normal = deck[:, 2]
        deck_center = self._deck_geom.xpos
        deck_top = deck_center + normal * self.model.geom_size[self._deck_id, 2]
        lever = -self.base_depth * rocket[:, 2]
        base = self._joint.qpos[:3] + lever
        pos = base - deck_top
        omega = self._joint.qvel[3:]
        deck_angular, deck_linear = self._deck_motion()
        vel = (
            self._joint.qvel[:3]
            + np.cross(rocket @ omega, lever)
            - deck_linear
            - np.cross(deck_angular, base - deck_center)
        )
        height = max(0.0, float(pos @ normal))
        approach = float(np.clip((10.0 - height) / 7.0, 0.0, 1.0))
        deck_weight = approach if self.deck_frame else 0.0
        if deck_weight:
            reference_up = deck_weight * normal + (1 - deck_weight) * np.array([0.0, 0.0, 1.0])
            reference_up /= np.linalg.norm(reference_up)
            heading_axis = rocket[:, 0] - np.dot(rocket[:, 0], reference_up) * reference_up
            heading_axis /= np.linalg.norm(heading_axis)
            rotation = np.stack((heading_axis, np.cross(reference_up, heading_axis), reference_up))
        else:
            heading = atan2(rocket[1, 0], rocket[0, 0])
            c, s = cos(heading), sin(heading)
            rotation = np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])
        local_pos, local_vel = rotation @ pos, rotation @ vel
        vel_error = local_vel - self.guidance.reference_velocity(local_pos)
        barge_velocity = self._barge.velocity if self._barge is not None else deck_linear[:2]
        feet = self._feet_near_deck()
        altitude = local_pos[2]
        original = (
            np.concatenate(
                (
                    local_pos,
                    local_vel,
                    rotation @ rocket[:, 0],
                    rotation @ rocket[:, 2],
                    omega - deck_weight * (rocket.T @ deck_angular),
                    rotation[:2, :2] @ barge_velocity,
                    feet,
                    vel_error,
                    [
                        copysign(log1p(abs(altitude)), altitude) / LOG_ALTITUDE_SCALE,
                        max(0.0, 1 - self._decisions / self._max_decisions),
                    ],
                )
            )
            / OBS_SCALES
        )

        spin = rocket.T @ (rocket @ omega - deck_angular)
        alignment = rocket.T @ normal
        normal_speed = float(vel @ normal)
        if self.shaping:
            close = float(np.clip((8.0 - height) / 7.0, 0.0, 1.0))
            angle = np.linalg.norm(rocket[:, 2] - normal)
            tangential_speed = np.linalg.norm(vel - normal_speed * normal)
            self._local_cost = close * (
                18.0 * angle
                + 3.5 * np.linalg.norm(spin[:2])
                + 0.8 * tangential_speed
                + 1.4 * max(0.0, -normal_speed - 1.0)
            )
            self._touch_cost = 95.0 * angle + 8.0 * np.linalg.norm(spin[:2])
        if not self.context:
            return original.astype(np.float32)

        context = [
            *(rotation @ normal)[:2] / 0.05,
            deck_linear[2] / 0.5,
            *(rotation @ deck_angular)[:2] / 0.05,
            self._fuel.remaining_kg / 80 if self._fuel is not None else 1.0,
            np.count_nonzero(contacts) / 4,
            float(self._impact_speed is not None),
            float(self.thrust_force.any()),
            *alignment[:2] / 0.05,
            *spin[:2] / 0.15,
            normal_speed / 2.0,
            min(height / 8.0, 2.0),
        ]
        context = np.asarray(context) * approach
        if self._wind is not None:
            context = np.concatenate((context, (rotation @ self._wind.velocity)[:2] / 8))
        return np.concatenate((original, context)).astype(np.float32)

    def _physics_step(self, thrust, tilt_x, tilt_y):
        return super()._physics_step(0.0 if self._impact_speed is not None else thrust, tilt_x, tilt_y)

    def step(self, action):
        made_contact = self._impact_speed is not None
        obs, reward, terminated, truncated, info = super().step(action)
        if info["outcome"] == "landed":
            offset = self._joint.qpos[:2] - self._deck_position[:2]
            info["distance_to_center_m"] = float(np.linalg.norm(offset))
        if self.shaping:
            reward -= 0.05 + self._local_cost
            if not made_contact and self._impact_speed is not None and info["outcome"] != "hard_landing":
                reward += 12.0 - min(24.0, self._touch_cost)
            if info["outcome"] == "landed":
                reward += 15 * max(0.0, 1 - info["distance_to_center_m"] / 7.5)
            elif truncated:
                reward -= 100
        return obs, float(reward), terminated, truncated, info
