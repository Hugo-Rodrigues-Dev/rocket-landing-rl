"""Contrat v2 sur la scène de Quentin, avec ou sans les vérins de Mathis."""

from math import cos, radians, sin, sqrt, tau

import mujoco
import numpy as np

from rocket_quentin.common.barge import HEAVE_AMPLITUDE
from rocket_quentin.common.env import LEG_NAMES, MAX_FLIGHT_TILT_COS
from rocket_quentin.ppo.terminal_env import TerminalEnv

V2_WAVE_TILT_DEG = 2.1


def add_suspension(spec):
    """Garde la position des pieds déployés et les 25 kg de chaque jambe."""
    rocket = spec.body("rocket")
    for name in LEG_NAMES:
        arm = spec.geom(name)
        foot_pos = arm.fromto[3:].copy()
        radius = arm.size[0]
        color = arm.rgba.copy()
        arm.name = f"{name}_arm"
        arm.mass = 17
        arm.fromto[5] += 0.6
        slider = rocket.add_body(name=f"{name}_slider", pos=foot_pos)
        slider.add_joint(
            name=f"{name}_suspension",
            type=mujoco.mjtJoint.mjJNT_SLIDE,
            axis=(0, 0, -1),
            limited=True,
            range=(-0.3, 0),
            stiffness=35_000,
            springref=0.02,
            damping=6000,
            armature=1,
        )
        slider.add_geom(
            type=mujoco.mjtGeom.mjGEOM_CAPSULE,
            fromto=(0, 0, 0, 0, 0, 0.6),
            size=(0.06, 0, 0),
            mass=3,
            contype=0,
            conaffinity=0,
            rgba=color,
        )
        slider.add_geom(
            name=name,
            type=mujoco.mjtGeom.mjGEOM_SPHERE,
            size=(radius, 0, 0),
            mass=5,
            rgba=color,
        )


class ContractV2TerminalEnv(TerminalEnv):
    rcs_phase = 2
    initial_fuel_kg = 50.0

    def __init__(self, phase, *, suspension=False, use_rcs=True, **kwargs):
        self.suspension = suspension
        if not use_rcs:
            self.rcs_phase = 5
        super().__init__(phase, **kwargs)
        if self._waves is not None:
            tilt = radians(V2_WAVE_TILT_DEG)
            self._waves.amplitude[:] = [HEAVE_AMPLITUDE, tilt, tilt]

    def _load_model(self, scene):
        spec = mujoco.MjSpec.from_file(str(scene))
        spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
        if self.suspension:
            add_suspension(spec)
        return spec.compile()

    def reset(self, **kwargs):
        self._crash_seen = False
        self._ignitions = 0
        return super().reset(**kwargs)

    def _sample_start(self):
        # Même ordre de tirage que le départ public de Mathis dans env/start.py.
        rng = self.np_random
        tilt = radians(rng.uniform(0, 10))
        heading, roll = rng.uniform(0, tau, size=2)
        inclination, spin = np.empty(4), np.empty(4)
        mujoco.mju_axisAngle2Quat(inclination, [cos(heading), sin(heading), 0], tilt)
        mujoco.mju_axisAngle2Quat(spin, [0, 0, 1], roll)
        mujoco.mju_mulQuat(self._joint.qpos[3:], inclination, spin)
        rotation = np.empty(9)
        mujoco.mju_quat2Mat(rotation, self._joint.qpos[3:])

        def disk(radius):
            distance = radius * sqrt(rng.uniform())
            angle = rng.uniform(0, tau)
            return distance * np.array([cos(angle), sin(angle)])

        offset = disk(30)
        altitude = rng.uniform(80, 120)
        self._joint.qpos[:3] = [*offset, 1 + altitude]
        self._joint.qpos[:3] += rotation.reshape(3, 3)[:, 2] * self.base_depth
        self._joint.qvel[:2] = disk(3)
        self._joint.qvel[2] = rng.uniform(-15, -5)
        self._joint.qvel[3:5] = rng.uniform(-0.1, 0.1, size=2)
        self._episode_start_difficulty = 1.0
        if self._barge is not None:
            self._barge.reset(rng)
        return None  # qpos contient déjà la pose complète au-dessus du pont nominal.

    def _apply_forces(self, thrust, tilt_x, tilt_y):
        self._ignitions += int(thrust > 0 and not self.engine_on)
        super()._apply_forces(thrust, tilt_x, tilt_y)

    def _check_outcome(self):
        # Les contacts courts sont mémorisés pendant le sous-pas. Le verdict est pris à la décision.
        contacts = np.zeros(4, dtype=bool)
        normal = self._deck_geom.xmat.reshape(3, 3)[:, 2]
        first_points = []
        for i, (first, second) in enumerate(self.data.contact.geom.tolist()):
            if first in (self._deck_id, self._sea_id):
                ground, other = first, second
            elif second in (self._deck_id, self._sea_id):
                ground, other = second, first
            else:
                continue
            self._crash_seen |= other == self._hull_id
            leg = self._leg_index.get(other)
            if leg is None or ground != self._deck_id:
                continue
            contact = self.data.contact[i]
            if abs(contact.frame[:3] @ normal) <= 0.5 or (contact.pos - self._deck_geom.xpos) @ normal < 0:
                continue
            contacts[leg] = True
            if self._impact_speed is None:
                first_points.append(contact.pos.copy())

        if first_points:
            angular, linear = self._deck_motion()
            rotation = self._rocket.xmat.reshape(3, 3)
            spin = rotation @ self._joint.qvel[3:]
            first = np.asarray(first_points)
            relative = self._joint.qvel[:3] + np.cross(spin, first - self._rocket.xpos)
            relative -= linear + np.cross(angular, first - self._deck_geom.xpos)
            self._impact_speed = float(-relative[:, 2].min())
            self._impact_tilt = float(np.degrees(np.arccos(np.clip(rotation[2, 2], -1, 1))))

        self._contacts = contacts
        return contacts, None

    def _decision_outcome(self, outcome):
        if self._crash_seen:
            return "crash"
        if self._impact_speed is not None and self._impact_speed > 2.0:
            return "hard_landing"
        if self._contacts.all():
            angular, linear = self._deck_motion()
            rotation = self._rocket.xmat.reshape(3, 3)
            relative = self._joint.qvel[:3] - linear
            relative -= np.cross(angular, self._rocket.xpos - self._deck_geom.xpos)
            spin = rotation @ self._joint.qvel[3:] - angular
            if np.linalg.norm(relative) < 0.2 and np.linalg.norm(spin) < 0.1:
                return "landed"

        deck = self._deck_geom.xmat.reshape(3, 3)
        top = self._deck_geom.xpos + deck[:, 2] * self.model.geom_size[self._deck_id, 2]
        base = self._rocket.xpos - self._rocket.xmat.reshape(3, 3)[:, 2] * self.base_depth
        position = deck.T @ (base - top)
        if position[2] < 0 and np.any(np.abs(position[:2]) > self._deck_half_size):
            return "water"
        if (
            np.linalg.norm(position[:2]) > 100
            or position[2] > 200
            or self._rocket.xmat[8] < MAX_FLIGHT_TILT_COS
        ):
            return "out_of_bounds"
        if self._decisions == self._flight_decisions and self._impact_speed is not None:
            self._max_decisions += round(2.0 / self.decision_interval)
        return None

    def engine_metrics(self):
        return {**super().engine_metrics(), "ignitions": self._ignitions if self._fuel is not None else None}
