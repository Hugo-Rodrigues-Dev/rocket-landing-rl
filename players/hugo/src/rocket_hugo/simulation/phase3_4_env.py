"""Phase 3 avec vagues, puis phase 4 avec vagues et vent."""

from math import cos, radians, sin, sqrt, tau
from xml.etree import ElementTree as ET

import gymnasium as gym
import mujoco
import numpy as np

from rocket_hugo.simulation.env import DECK_HALF_M
from rocket_hugo.simulation.phase1_env import _bounded
from rocket_hugo.simulation.phase2_env import ContractFuelBargeEnv
from rocket_hugo.simulation.vertical import CONTROL_DT_S

WAVE_AMPLITUDES = np.array((0.5, radians(2.1), radians(2.1)))


class WaveBargeEnv(ContractFuelBargeEnv):
    def __init__(self):
        super().__init__()
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, shape=(27,), dtype=np.float32)
        self._wave_joints = [self.model.joint(f"barge_{axis}").id for axis in ("heave", "roll", "pitch")]
        self._wave_pos = self.model.jnt_qposadr[self._wave_joints]
        self._wave_vel = self.model.jnt_dofadr[self._wave_joints]

    def _barge_body(self):
        barge = super()._barge_body()
        ET.SubElement(barge, "joint", name="barge_heave", type="slide", axis="0 0 1")
        # Le centre de la surface du pont sert de pivot aux deux rotations.
        ET.SubElement(barge, "joint", name="barge_roll", type="hinge", axis="1 0 0", pos="0 0 1")
        ET.SubElement(barge, "joint", name="barge_pitch", type="hinge", axis="0 1 0", pos="0 0 1")
        return barge

    def _initialize_scene(self):
        # Un générateur séparé conserve la même dérive horizontale en phases 3 et 4.
        rng = np.random.default_rng(self.np_random.integers(2**32))
        self._wave_frequency = tau / np.array((8.0, *rng.uniform(6, 10, 2)))
        self._wave_phase = rng.uniform(0, tau, 3)
        self._initialize_disturbance(rng)
        self._set_wave_state()
        mujoco.mj_forward(self.model, self.data)
        # Préserve la garde au pont des départs tirés au-dessus du pont de référence.
        displacement = super()._relative_position()
        normal = self._deck_rotation()[:, 2]
        self.data.qpos[2] += self.data.qpos[self._wave_pos[0]] - (normal[:2] @ displacement[:2]) / normal[2]

    def _initialize_disturbance(self, rng):
        pass

    def _set_wave_state(self):
        angle = self._wave_frequency * self.data.time + self._wave_phase
        self.data.qpos[self._wave_pos] = WAVE_AMPLITUDES * np.sin(angle)
        self.data.qvel[self._wave_vel] = WAVE_AMPLITUDES * self._wave_frequency * np.cos(angle)

    def _advance_physics(self):
        super()._advance_physics()
        # Les positions et vitesses analytiques deviennent celles du corps pour le sous-pas suivant.
        self._set_wave_state()

    def _deck_rotation(self):
        return self.data.site_xmat[self._deck_center].reshape(3, 3)

    def _deck_angular_velocity(self):
        return self.data.qvel[self._wave_vel[1:]] @ self.data.xaxis[self._wave_joints[1:]]

    def _relative_position(self):
        displacement = super()._relative_position()
        # La distance utilisée pour le centrage reste horizontale.
        displacement[2] = self._deck_rotation()[:, 2] @ displacement
        return displacement

    def _velocity_over_deck(self, point):
        rotation = self._deck_rotation()
        offset = point - self.data.site_xpos[self._deck_center]
        normal = rotation[:, 2]
        # Mesure le point du pont à la verticale de la fusée, borné aux bords du pont.
        offset[2] = -(normal[:2] @ offset[:2]) / normal[2]
        local = np.clip(rotation[:, :2].T @ offset, -DECK_HALF_M, DECK_HALF_M)
        deck_velocity = np.array((*self.data.qvel[self._barge_vel], self.data.qvel[self._wave_vel[0]]))
        deck_velocity += np.cross(self._deck_angular_velocity(), rotation[:, :2] @ local)
        return self._velocity_at(point) - deck_velocity

    def _angular_velocity_over_deck(self):
        rotation = self.data.xmat[self._rocket].reshape(3, 3)
        return self.data.qvel[3:6] - rotation.T @ self._deck_angular_velocity()

    def _observation(self, feet):
        normal = self._deck_rotation()[:2, 2] / WAVE_AMPLITUDES[1]
        vertical_speed = self.data.qvel[self._wave_vel[0]] / 0.5
        angular_speed = self._deck_angular_velocity()[:2] / 0.05
        return np.concatenate(
            (super()._observation(feet), normal, [vertical_speed], angular_speed), dtype=np.float32
        )

    def _info(self, outcome):
        return {
            **super()._info(outcome),
            "deck_heave_m": float(self.data.qpos[self._wave_pos[0]]),
            "deck_tilt_deg": np.degrees(self.data.qpos[self._wave_pos[1:]]).tolist(),
        }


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
