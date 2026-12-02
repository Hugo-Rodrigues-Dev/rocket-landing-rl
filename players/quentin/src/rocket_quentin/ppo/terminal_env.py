"""Atterrissage terminal et mesure de la poussée réellement appliquée."""

from math import acos, degrees, sqrt

import numpy as np

from rocket_quentin.common.env import RocketLandingEnv
from rocket_quentin.common.thrust import MAX_THRUST_N
from rocket_quentin.ppo.settling_env import SettlingEnv


def remap_throttle(action):
    """Place l'extinction sous zéro, puis répartit les commandes de 60 à 100 %."""
    action = np.asarray(action, dtype=np.float64).copy()
    if action.ndim == 1:
        throttle = min(max(action[0], -1.0), 1.0)
        action[0] = -1.0 if throttle < 0 else 0.2 + 0.8 * throttle
    else:
        throttle = np.clip(action[..., 0], -1, 1)
        action[..., 0] = np.where(throttle < 0, -1.0, 0.2 + 0.8 * throttle)
    return action


class TerminalEnv(SettlingEnv):
    def __init__(
        self,
        phase,
        *,
        auto_cut=True,
        terminal_reward=False,
        measured_reward=False,
        centered_throttle=False,
        control_hz=10,
        mathis_landing=False,
        restart_cost=0.0,
        lateral_reward=0.0,
        support_reward=0.0,
        soft_contact_reward=0.0,
        **kwargs,
    ):
        super().__init__(phase, control_interval=1 / control_hz, **kwargs)
        self.auto_cut = auto_cut
        self.terminal_reward = terminal_reward
        self.centered_throttle = centered_throttle
        self.measured_reward = measured_reward
        self.mathis_landing = mathis_landing
        self.restart_cost = restart_cost
        self.lateral_reward = lateral_reward
        self.support_reward = support_reward
        self.soft_contact_reward = soft_contact_reward
        self._flight_decisions = self._max_decisions

    def reset(self, **kwargs):
        self._max_decisions = self._flight_decisions
        self.contact_time = None
        self.contact_alignment_reward = 0.0
        self.first_off_after_contact = None
        self.last_shutdown = None
        self.post_contact_restarts = 0
        self.powered_after_contact = 0.0
        self.post_contact_effort = 0.0
        self.supported_effort = 0.0
        self.engine_on = False
        obs, info = super().reset(**kwargs)
        self.engine_on = bool(self.thrust_force.any())
        return obs, info

    def clearance(self):
        """Distance normale entre le pied le plus bas et le plan instantané du pont."""
        return self._altitude() * self._deck_geom.xmat[8]

    def geometry(self):
        deck = self._deck_geom.xmat.reshape(3, 3)
        normal = deck[:, 2]
        rocket = self._rocket.xmat.reshape(3, 3)
        angular, linear = self._deck_motion()
        lever = -self.base_depth * rocket[:, 2]
        base = self._joint.qpos[:3] + lever
        world_spin = rocket @ self._joint.qvel[3:]
        relative_v = self._joint.qvel[:3] + np.cross(world_spin, lever)
        relative_v -= linear + np.cross(angular, base - self._deck_geom.xpos)
        local_v = deck.T @ relative_v
        local_up = deck.T @ rocket[:, 2]
        radius = np.linalg.norm((deck.T @ (base - self._deck_position))[:2])
        angle = degrees(acos(float(np.clip(local_up[2], -1, 1))))
        return {
            "height_m": self.clearance(),
            "radius_m": float(radius),
            "tilt_deg": angle,
            "deck_tilt_deg": degrees(acos(float(np.clip(normal[2], -1, 1)))),
            "descent_m_s": float(-local_v[2]),
            "lateral_m_s": float(np.linalg.norm(local_v[:2])),
            "spin_rad_s": float(np.linalg.norm(world_spin - angular)),
            "deck_heave_m_s": float(
                (linear + np.cross(angular, self._deck_position - self._deck_geom.xpos))[2]
            ),
            "deck_spin_rad_s": float(np.linalg.norm(angular)),
            "fuel_kg": self._fuel.remaining_kg if self._fuel is not None else None,
            "time_left_s": max(0.0, self._max_decisions * self.decision_interval - self.data.time),
            "thrust_fraction": float(np.linalg.norm(self.thrust_force) / MAX_THRUST_N),
        }

    def _physics_step(self, thrust, tilt_x, tilt_y):
        if self.auto_cut and self.contact_time is not None:
            thrust = 0.0
        return RocketLandingEnv._physics_step(self, thrust, tilt_x, tilt_y)

    def _check_outcome(self):
        contacts, outcome = super()._check_outcome()
        if not self.mathis_landing or outcome is not None or not self._feet_near_deck().all():
            return contacts, outcome
        angular, linear = self._deck_motion()
        rotation = self._rocket.xmat.reshape(3, 3)
        relative_velocity = self._joint.qvel[:3] - linear
        relative_velocity -= np.cross(angular, self._rocket.xpos - self._deck_geom.xpos)
        relative_spin = rotation @ self._joint.qvel[3:] - angular
        if np.linalg.norm(relative_velocity) < 0.2 and np.linalg.norm(relative_spin) < 0.1:
            return contacts, "landed"
        return contacts, None

    def _advance(self, thrust, tilt_x, tilt_y):
        before = self.data.time
        had_contact = self.contact_time is not None
        on = bool(thrust > 0)
        supported = np.count_nonzero(self._contacts) >= 2
        contacts, outcome = super()._advance(thrust, tilt_x, tilt_y)
        if not had_contact and self._impact_speed is not None:
            self.contact_time = float(self.data.time)
            if self.terminal_reward and self._impact_speed <= 2:
                state = self.geometry()
                error = state["tilt_deg"] / 4 + state["spin_rad_s"] / 0.2
                if self.measured_reward:
                    error += (state["lateral_m_s"] / 1.2) ** 2
                self.contact_alignment_reward = float(12 * np.exp(-error))
                if self.lateral_reward:
                    drift = (state["lateral_m_s"] / 0.6) ** 2
                    self.contact_alignment_reward -= 2 * self.lateral_reward * drift / (1 + drift)
                if self.soft_contact_reward:
                    speed = max(0, self._impact_speed - 0.8) / 0.5
                    speed_error = speed**2
                    self.contact_alignment_reward -= (
                        3 * self.soft_contact_reward * speed_error / (1 + speed_error)
                    )
            if not on:
                self.first_off_after_contact = self.contact_time
        if (
            self.mathis_landing
            and self.contact_time is not None
            and self._decisions == self._flight_decisions
        ):
            self._max_decisions = self._flight_decisions + round(2.0 / self.decision_interval)
        if self.engine_on and not on:
            self.last_shutdown = float(before)
            if had_contact and self.first_off_after_contact is None:
                self.first_off_after_contact = float(before)
        if had_contact and on:
            self.post_contact_restarts += int(not self.engine_on)
            elapsed = self.data.time - before
            effort = elapsed * thrust / MAX_THRUST_N
            self.powered_after_contact += elapsed
            self.post_contact_effort += effort
            if supported:
                self.supported_effort += effort
        self.engine_on = on
        return contacts, outcome

    def step(self, action):
        if self.centered_throttle:
            action = remap_throttle(action)
        touched_before = self.contact_time is not None
        effort_before = self.supported_effort
        restarts_before = self.post_contact_restarts
        obs, reward, terminated, truncated, info = super().step(action)
        if self.terminal_reward:
            interval_scale = self.decision_interval / 0.1
            reward -= 0.05 * interval_scale + 2.0 * (self.supported_effort - effort_before)
            reward -= self.restart_cost * (self.post_contact_restarts - restarts_before)
            if not touched_before and self.contact_time is not None and info["outcome"] != "hard_landing":
                reward += self.contact_alignment_reward
            if self.contact_time is None and self.clearance() < 5:
                state = self.geometry()
                near = np.clip(1 - state["height_m"] / 5, 0, 1)
                error = state["tilt_deg"] / 5 + state["spin_rad_s"] / 0.3
                error += 0.4 * state["lateral_m_s"] + 0.8 * max(0, state["descent_m_s"] - 0.65)
                if self.measured_reward:
                    braking_limit = sqrt(0.65**2 + 4.5 * max(0, state["height_m"]))
                    overspeed = max(0, state["descent_m_s"] - braking_limit)
                    error = (
                        (state["tilt_deg"] / 6) ** 2
                        + (state["spin_rad_s"] / 0.25) ** 2
                        + (state["lateral_m_s"] / 0.75) ** 2
                        + overspeed**2
                    )
                    reward -= interval_scale * near * 1.25 * error / (1 + error)
                else:
                    reward -= interval_scale * near * min(2.0, error) * 0.45
                if self.lateral_reward:
                    drift = (state["lateral_m_s"] / 0.6) ** 2
                    reward -= interval_scale * near * self.lateral_reward * drift / (1 + drift)
                if self.soft_contact_reward:
                    limit = sqrt(0.75**2 + 2.5 * max(0, state["height_m"]))
                    speed = max(0, state["descent_m_s"] - limit) / 0.5
                    speed_error = speed**2
                    reward -= (
                        interval_scale * near * self.soft_contact_reward * speed_error / (1 + speed_error)
                    )
            if self.support_reward and self.contact_time is not None and not terminated:
                state = self.geometry()
                error = (
                    (state["tilt_deg"] / 8) ** 2
                    + (state["spin_rad_s"] / 0.15) ** 2
                    + (state["lateral_m_s"] / 0.5) ** 2
                    + (state["descent_m_s"] / 0.5) ** 2
                )
                missing_support = 1 - np.count_nonzero(self._contacts) / len(self._contacts)
                reward -= interval_scale * self.support_reward * (missing_support + error / (1 + error))
            if info["outcome"] == "landed":
                reward += 15 * max(0, 1 - info["distance_to_center_m"] / 7.5)
                reward += 8 * int(not self.engine_on)
            elif truncated:
                reward -= 100
        return obs, float(reward), terminated, truncated, info

    def engine_metrics(self):
        contact = self.contact_time
        return {
            "contact_time_s": contact,
            "first_off_relative_s": (
                None
                if contact is None or self.first_off_after_contact is None
                else self.first_off_after_contact - contact
            ),
            "last_shutdown_relative_s": (
                None
                if contact is None or self.last_shutdown is None or self.engine_on
                else self.last_shutdown - contact
            ),
            "powered_after_contact_s": self.powered_after_contact,
            "post_contact_restarts": self.post_contact_restarts,
            "engine_on_at_end": self.engine_on,
        }
