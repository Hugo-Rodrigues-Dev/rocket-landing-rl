"""Environnement Gymnasium pour atterrir sur une barge fixe ou mobile."""

from math import cos, radians, sin, sqrt, tau
from pathlib import Path

import gymnasium as gym
import mujoco
import numpy as np

from rocket_quentin.common.barge import BargeMotion
from rocket_quentin.common.fuel import INITIAL_FUEL_KG, FuelSystem
from rocket_quentin.common.thrust import MAX_GIMBAL_DEG, MAX_THRUST_N, apply_thrust
from rocket_quentin.common.wind import RCS_TORQUE_LIMITS, Wind, drag_force

SCENE_PATH = Path(__file__).parent / "assets" / "scene.xml"
MOVING_SCENE_PATH = SCENE_PATH.with_name("scene_phase1.xml")
WAVES_SCENE_PATH = SCENE_PATH.with_name("scene_phase3.xml")
DECISION_INTERVAL = 0.05
MAX_DECISIONS = 600
MAX_FLIGHT_TILT_DEG = 60.0
MAX_FLIGHT_TILT_COS = cos(radians(MAX_FLIGHT_TILT_DEG))
OBSERVATION_SIZES = (19, 21, 22, 29, 31)
ACTION_SIZES = (3, 3, 3, 3, 6)
LEG_NAMES = ("leg_ne", "leg_nw", "leg_se", "leg_sw")
CURRICULUM_POWER = 3
EASY_START = {
    "altitude_m": (0.04, 0.09),
    "offset_radius_m": 0.2,
    "vertical_speed_m_s": (-0.45, -0.2),
    "horizontal_speed_m_s": 0.03,
    "max_tilt_deg": 0.15,
}


class RocketLandingEnv(gym.Env):
    """Observations en unités SI et commandes continues dans [-1, 1]."""

    easy_start = EASY_START
    curriculum_power = CURRICULUM_POWER
    rcs_phase = 4
    initial_fuel_kg = INITIAL_FUEL_KG

    def __init__(
        self,
        start_difficulty: float = 1.0,
        *,
        altitude_only: bool = False,
        phase: int = 0,
        decision_interval: float = DECISION_INTERVAL,
    ):
        if phase not in range(len(OBSERVATION_SIZES)):
            raise ValueError("Les phases disponibles vont de 0 à 4.")
        if decision_interval not in (DECISION_INTERVAL, 0.1):
            raise ValueError("L'intervalle de décision doit être 0,05 ou 0,1 s.")
        self.set_start_difficulty(start_difficulty)
        self.altitude_only = altitude_only
        scene = (SCENE_PATH, MOVING_SCENE_PATH, MOVING_SCENE_PATH, WAVES_SCENE_PATH, WAVES_SCENE_PATH)[phase]
        self.model = self._load_model(scene)
        self.data = mujoco.MjData(self.model)
        self._barge = BargeMotion(self.model, self.data, waves=phase >= 3) if phase >= 1 else None
        self._waves = self._barge.waves if self._barge is not None else None
        self._fuel = FuelSystem(self.model, self.initial_fuel_kg) if phase >= 2 else None
        self.rcs_enabled = phase >= self.rcs_phase
        self.phase = phase
        self._wind = None
        self._rcs = np.zeros(3)
        self.thrust_force = np.zeros(3)
        self.action_space = gym.spaces.Box(-1.0, 1.0, shape=(6 if self.rcs_enabled else 3,), dtype=np.float32)
        self.observation_space = gym.spaces.Box(
            -np.inf, np.inf, shape=(OBSERVATION_SIZES[phase],), dtype=np.float32
        )
        self._physics_interval = self.model.opt.timestep
        self._substeps = round(decision_interval / self._physics_interval)
        self._max_decisions = round(MAX_DECISIONS * DECISION_INTERVAL / decision_interval)
        self.decision_interval = decision_interval
        self._joint = self.data.joint("rocket_free")
        self._rocket = self.data.body("rocket")
        self._hull_id = self.model.geom("hull").id
        self._sea_id = self.model.geom("sea").id
        deck = self.model.geom("deck")
        self._deck_geom = self.data.geom("deck")
        self._deck_position = (
            self.data.body("barge").xpos if self._waves is not None else self._deck_geom.xpos
        )
        self._deck_id = deck.id
        self._deck_height = float(deck.pos[2] + deck.size[2])
        self._deck_half_size = deck.size[:2].copy()
        self._legs = [self.model.geom(name).id for name in LEG_NAMES]
        self._leg_index = {geom: index for index, geom in enumerate(self._legs)}
        self._decisions = 0
        self._impact_speed = None
        self._impact_tilt = None
        self._contacts = np.zeros(4, dtype=bool)
        self._needs_reset = True

    def _load_model(self, scene: Path) -> mujoco.MjModel:
        return mujoco.MjModel.from_xml_path(str(scene))

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if self._fuel is not None:
            self._fuel.reset()
        mujoco.mj_resetData(self.model, self.data)
        self.thrust_force.fill(0)
        if self._barge is not None:
            self._barge.reset()
        self._decisions = 0
        self._impact_speed = None
        self._impact_tilt = None
        self._episode_start_difficulty = None
        self._contacts.fill(False)
        self._needs_reset = False

        vertical_demo = options and options.get("vertical_demo")
        if vertical_demo:
            self._joint.qpos[:3] = 0
            self._joint.qpos[:2] = options.get("initial_position_xy", (0.0, 0.0))
            pitch = radians(options.get("initial_pitch_deg", 0.0))
            mujoco.mju_axisAngle2Quat(self._joint.qpos[3:], [0, 1, 0], pitch)
            self._joint.qvel[:2] = options.get("initial_velocity_xy", (0.0, 0.0))
            self._joint.qvel[2] = -10.0
            altitude = 100.0
        else:
            altitude = self._sample_start()
        if self._waves is not None:
            self._waves.reset(self.np_random)
        if self.phase == 4:
            # Le vent possède son propre flux aléatoire, sans déplacer les tirages de la barge.
            self._wind = Wind(self.np_random.spawn(1)[0])
        self._rcs.fill(0)
        mujoco.mj_kinematics(self.model, self.data)
        if altitude is not None:
            self._joint.qpos[2] += altitude - self._altitude()
        mujoco.mj_forward(self.model, self.data)
        info = {"outcome": None}
        if self._fuel is not None:
            info["fuel_remaining_kg"] = self._fuel.remaining_kg
        return self._observation(self._contacts), info

    def set_start_difficulty(self, difficulty: float, *, previous_level_share: float = 0.0) -> None:
        """Règle les prochains départs et la part tirée au palier précédent."""
        if not 0.0 <= difficulty <= 1.0:
            raise ValueError("La difficulté doit être comprise entre 0 et 1.")
        if not 0.0 <= previous_level_share < 1.0:
            raise ValueError("La part de départs précédents doit être comprise entre 0 et 1 exclu.")
        self._previous_start_difficulty = self.start_difficulty if previous_level_share else difficulty
        self._previous_level_share = previous_level_share
        self.start_difficulty = difficulty

    def _choose_difficulty(self):
        if self._previous_level_share and self.np_random.random() < self._previous_level_share:
            return self._previous_start_difficulty
        return self.start_difficulty

    def _sample_start(self):
        """Tire un départ du curriculum et renvoie l'altitude visée."""
        difficulty = self._choose_difficulty()
        self._episode_start_difficulty = difficulty
        altitude_blend = difficulty**self.curriculum_power
        other_blend = 0.0 if self.altitude_only else altitude_blend

        def mix(easy, full, blend=other_blend):
            return full if blend == 1.0 else easy + blend * (full - easy)

        direction = self.np_random.uniform(0, tau)
        tilt = radians(self.np_random.uniform(0, mix(self.easy_start["max_tilt_deg"], 10)))
        roll = self.np_random.uniform(0, tau)
        inclination = np.empty(4)
        spin = np.empty(4)
        mujoco.mju_axisAngle2Quat(inclination, [cos(direction), sin(direction), 0], tilt)
        mujoco.mju_axisAngle2Quat(spin, [0, 0, 1], roll)
        mujoco.mju_mulQuat(self._joint.qpos[3:], inclination, spin)

        self._joint.qpos[:2] = self._sample_disk(mix(self.easy_start["offset_radius_m"], 30))
        easy_low_altitude, easy_high_altitude = self.easy_start["altitude_m"]
        altitude = self.np_random.uniform(
            mix(easy_low_altitude, 80, altitude_blend), mix(easy_high_altitude, 120, altitude_blend)
        )
        self._joint.qvel[:2] = self._sample_disk(mix(self.easy_start["horizontal_speed_m_s"], 3))
        easy_min_speed, easy_max_speed = self.easy_start["vertical_speed_m_s"]
        self._joint.qvel[2] = self.np_random.uniform(mix(easy_min_speed, -15), mix(easy_max_speed, -5))
        return altitude

    def step(self, action):
        if self._needs_reset:
            raise gym.error.ResetNeeded("Appelle reset() avant de commencer un épisode.")
        action = np.asarray(action, dtype=np.float64)
        if action.shape != self.action_space.shape or not np.isfinite(action).all():
            raise ValueError(
                f"Une action de phase {self.phase} doit contenir {self.action_space.shape[0]} nombres finis."
            )
        action = np.clip(action, -1, 1)
        throttle, tilt_x, tilt_y = action[:3]
        if self.rcs_enabled:
            self._rcs[:] = action[3:] * RCS_TORQUE_LIMITS
        thrust = (throttle + 1) * MAX_THRUST_N / 2
        self._decisions += 1
        if self._barge is not None:
            self._barge.choose_target(self.np_random, self.decision_interval)

        for _ in range(self._substeps):
            contacts, outcome = self._physics_step(thrust, tilt_x * MAX_GIMBAL_DEG, tilt_y * MAX_GIMBAL_DEG)
            if outcome is not None:
                break
        if self._wind is not None:
            self._wind.advance(self.decision_interval)

        outcome = self._decision_outcome(outcome)
        terminated = outcome is not None
        truncated = not terminated and self._decisions >= self._max_decisions
        self._needs_reset = terminated or truncated
        info = {"outcome": "timeout" if truncated else outcome}
        if self._fuel is not None:
            info["fuel_remaining_kg"] = self._fuel.remaining_kg
        if self._needs_reset:
            info["start_difficulty"] = self._episode_start_difficulty
            info["episode_steps"] = self._decisions
        if outcome == "out_of_bounds":
            info["out_of_bounds_tilt"] = bool(self._rocket.xmat[8] < cos(radians(MAX_FLIGHT_TILT_DEG)))
        if self._impact_speed is not None:
            info["impact_speed_m_s"] = self._impact_speed
            info["impact_tilt_deg"] = self._impact_tilt
        reward = 0.0
        if terminated:
            reward = 100.0 if outcome == "landed" else -100.0
        return self._observation(contacts), reward, terminated, truncated, info

    def _physics_step(self, thrust: float, tilt_x: float, tilt_y: float):
        if self._fuel is None:
            return self._advance(thrust, tilt_x, tilt_y)

        interval = self._physics_interval
        burn_duration = self._fuel.burn(thrust, interval)
        if burn_duration == 0:
            return self._advance(0.0, tilt_x, tilt_y)
        if burn_duration == interval:
            return self._advance(thrust, tilt_x, tilt_y)

        # Le dernier pas peut être partagé entre moteur allumé et roue libre.
        self.model.opt.timestep = burn_duration
        try:
            contacts, outcome = self._advance(thrust, tilt_x, tilt_y)
            if outcome is not None:
                return contacts, outcome
            self.model.opt.timestep = interval - burn_duration
            return self._advance(0.0, tilt_x, tilt_y)
        finally:
            self.model.opt.timestep = interval

    def _apply_forces(self, thrust: float, tilt_x: float, tilt_y: float):
        apply_thrust(self.model, self.data, thrust, tilt_x, tilt_y)
        wrench = self.data.xfrc_applied[self._rocket.id]
        self.thrust_force[:] = wrench[:3]
        if self._wind is not None:
            wrench[:3] += drag_force(self._joint.qvel[:3] - self._wind.velocity)
        if self.rcs_enabled:
            wrench[3:] += self._rocket.xmat.reshape(3, 3) @ self._rcs

    def _advance(self, thrust: float, tilt_x: float, tilt_y: float):
        self._apply_forces(thrust, tilt_x, tilt_y)
        if self._barge is None:
            mujoco.mj_step(self.model, self.data)
        else:
            self._barge.step()
        # Relit les contacts à la position atteinte, avant le prochain pas de physique.
        mujoco.mj_forward(self.model, self.data)
        return self._check_outcome()

    def _decision_outcome(self, outcome):
        return outcome

    def _sample_disk(self, radius):
        direction = self.np_random.uniform(0, tau)
        # La racine répartit uniformément les points sur la surface du disque.
        return radius * sqrt(self.np_random.random()) * np.array([cos(direction), sin(direction)])

    def _altitude(self):
        # Le bas d'une capsule est son centre moins sa demi-longueur projetée et son rayon.
        radii, half_lengths = self.model.geom_size[self._legs, :2].T
        if self._waves is not None:
            normal = self._deck_geom.xmat.reshape(3, 3)[:, 2]
            centers = (self.data.geom_xpos[self._legs] - self._deck_position) @ normal
            axes = self.data.geom_xmat[self._legs].reshape(-1, 3, 3)[:, :, 2]
            return float(np.min(centers - np.abs(axes @ normal) * half_lengths - radii) / normal[2])
        centers = self.data.geom_xpos[self._legs, 2]
        axis_z = self.data.geom_xmat[self._legs, 8]
        return float(np.min(centers - np.abs(axis_z) * half_lengths - radii) - self._deck_height)

    def _deck_motion(self) -> tuple[np.ndarray, np.ndarray]:
        motion = np.empty(6)
        mujoco.mj_objectVelocity(self.model, self.data, mujoco.mjtObj.mjOBJ_GEOM, self._deck_id, motion, 0)
        return motion[:3], motion[3:]

    def _observation(self, contacts):
        rotation = self._rocket.xmat.reshape(3, 3)
        position = [*(self._joint.qpos[:2] - self._deck_position[:2]), self._altitude()]
        velocity = self._joint.qvel.copy()
        values = [position, velocity, rotation[:, 0], rotation[:, 2]]
        if self._barge is not None:
            velocity[:2] -= self._barge.velocity
            values.append(self._barge.velocity)
        if self._fuel is not None:
            values.append([self._fuel.remaining_kg])
        if self._waves is not None:
            normal = self._deck_geom.xmat.reshape(3, 3)[:, 2]
            angular, _ = self._deck_motion()
            # Vitesse verticale du pont à l'aplomb de la fusée.
            velocity[2] -= self._waves.velocity[0] + angular[0] * position[1] - angular[1] * position[0]
            values.extend((normal, angular, self._waves.velocity[:1]))
        if self._wind is not None:
            values.append(self._wind.velocity[:2])
        return np.concatenate((*values, contacts)).astype(np.float32)

    def _check_outcome(self):
        contacts = np.zeros(4, dtype=bool)
        rotation = self._rocket.xmat.reshape(3, 3)
        velocity = self._joint.qvel[:3]
        angular_velocity = self._joint.qvel[3:]
        deck_rotation = self._deck_geom.xmat.reshape(3, 3)
        normal = deck_rotation[:, 2]
        deck_motion = None
        crash = False
        impact_speeds = []
        physics_contacts = self.data.contact
        for contact_no, (first, second) in enumerate(physics_contacts.geom.tolist()):
            if first == self._deck_id or first == self._sea_id:
                ground, other = first, second
            elif second == self._deck_id or second == self._sea_id:
                ground, other = second, first
            else:
                continue
            if other == self._hull_id:
                crash = True
            if ground != self._deck_id or (index := self._leg_index.get(other)) is None:
                continue
            contact = physics_contacts[contact_no]
            if abs(contact.frame[:3] @ normal) <= 0.5 or (contact.pos - self._deck_geom.xpos) @ normal < 0:
                continue
            contacts[index] = True
            if not self._contacts[index]:
                lever = contact.pos - self._rocket.xpos
                point_velocity = velocity + np.cross(rotation @ angular_velocity, lever)
                if self._waves is not None:
                    if deck_motion is None:
                        deck_motion = self._deck_motion()
                    deck_angular, deck_linear = deck_motion
                    point_velocity -= deck_linear + np.cross(deck_angular, contact.pos - self._deck_geom.xpos)
                impact_speeds.append(float(-point_velocity[2]))

        self._contacts = contacts
        if impact_speeds and self._impact_speed is None:
            self._impact_speed = max(impact_speeds)
            self._impact_tilt = float(np.degrees(np.arccos(np.clip(rotation[2, 2], -1, 1))))
        if crash:
            return contacts, "crash"
        if max(impact_speeds, default=0.0) > 2.0:
            return contacts, "hard_landing"
        if contacts.all():
            relative_velocity = velocity.copy()
            relative_angular = angular_velocity
            if self._waves is not None:
                deck_angular, deck_linear = deck_motion if deck_motion is not None else self._deck_motion()
                relative_velocity -= deck_linear + np.cross(
                    deck_angular, self._rocket.xpos - self._deck_geom.xpos
                )
                relative_angular = rotation @ angular_velocity - deck_angular
            elif self._barge is not None:
                relative_velocity[:2] -= self._barge.velocity
            if np.linalg.norm(relative_velocity) < 0.2 and np.linalg.norm(relative_angular) < 0.1:
                return contacts, "landed"
        base = self.data.site("nozzle").xpos
        if self._waves is not None:
            base_relative = deck_rotation.T @ (base - self._deck_position)
            below, offset = base_relative[2] < 0, base_relative[:2]
        else:
            below, offset = base[2] < self._deck_height, base[:2] - self._deck_position[:2]
        if below and np.any(np.abs(offset) > self._deck_half_size):
            return contacts, "water"
        radius = np.linalg.norm(self._joint.qpos[:2] - self._deck_position[:2])
        # Pour les attitudes proches de la verticale, évite l'arccos à chaque sous-pas.
        overtilt = rotation[2, 2] <= MAX_FLIGHT_TILT_COS and (
            float(np.degrees(np.arccos(np.clip(rotation[2, 2], -1, 1)))) > MAX_FLIGHT_TILT_DEG
        )
        if radius > 100 or self._altitude() > 200 or overtilt:
            return contacts, "out_of_bounds"
        return contacts, None
