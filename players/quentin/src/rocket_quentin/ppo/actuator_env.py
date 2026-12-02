"""Variante de mesure avec actionneurs MuJoCo, pour les phases 3 et 4."""

import mujoco
import numpy as np

from rocket_quentin.common.thrust import thrust_in_body_frame
from rocket_quentin.common.wind import drag_force
from rocket_quentin.ppo.terminal_env import TerminalEnv


class ActuatorTerminalEnv(TerminalEnv):
    def _load_model(self, scene):
        spec = mujoco.MjSpec.from_file(str(scene))
        # Le site de la tuyère porte trois forces et trois couples dans le repère du corps.
        for i, gear in enumerate(np.eye(6)):
            actuator = spec.add_actuator(
                name=f"engine_{i}",
                target="nozzle",
                trntype=mujoco.mjtTrn.mjTRN_SITE,
                gear=gear,
            )
            actuator.set_to_motor()
        return spec.compile()

    def _apply_forces(self, thrust, tilt_x, tilt_y):
        force = thrust_in_body_frame(thrust, tilt_x, tilt_y)
        self.data.ctrl[:3] = force
        self.data.ctrl[3:] = self._rcs
        self.thrust_force[:] = self._rocket.xmat.reshape(3, 3) @ force
        if self._wind is not None:
            self.data.xfrc_applied[self._rocket.id, :3] = drag_force(
                self._joint.qvel[:3] - self._wind.velocity
            )
