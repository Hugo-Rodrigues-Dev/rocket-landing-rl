"""Applique le protocole de Mathis à la géométrie et aux masses de Quentin."""

from typing import override

import mujoco
import numpy as np

from rocket_mathis.env import EnvConfig, RocketLandingEnv, reward
from rocket_mathis.env.observation import encode
from rocket_mathis.sim.engine import ACTUATORS
from rocket_mathis.sim.scene import BASE_DEPTH, DECK_HALF, DECK_TOP_Z, FEET
from rocket_mathis.sim.sensors import Sensors
from rocket_quentin.common.env import LEG_NAMES, SCENE_PATH
from rocket_quentin.ppo.contract_v2_env import add_suspension

SCENE = SCENE_PATH.with_name("scene_ppo_grouped.xml")


class GroupedSensors(Sensors):
    @override
    def feet_on_deck(self, data: mujoco.MjData) -> np.ndarray:
        feet = self.rocket.feet
        if self.model.geom_type[feet[0]] == mujoco.mjtGeom.mjGEOM_SPHERE:
            near_deck = super().feet_on_deck(data)
            # Avec les amortisseurs, les quatre pieds doivent réellement toucher le pont.
            if near_deck.all():
                mujoco.mj_fwdPosition(self.model, data)
                return self.contacts(data)[0]
            return near_deck

        # Mesure la pointe inférieure des capsules dans le repère du pont.
        rotation = self.barge.rotation(data)
        axes = data.geom_xmat[feet].reshape(-1, 3, 3)[:, :, 2] @ rotation
        radii, half_lengths = self.model.geom_size[feet, :2].T
        offsets = (np.sign(axes[:, 2]) * half_lengths)[:, None] * axes
        tips = (data.geom_xpos[feet] - data.xpos[self.barge.body]) @ rotation - offsets
        over_deck = np.abs(tips[:, :2]).max(axis=1) <= DECK_HALF
        return over_deck & (tips[:, 2] - radii - DECK_TOP_Z < 0.01)


class GroupedEnv(RocketLandingEnv):
    """Réutilise la dynamique de décision, le reset et la récompense de Mathis."""

    def __init__(
        self,
        config: EnvConfig | None = None,
        *,
        render_mode: str | None = None,
        suspension: bool = False,
    ):
        config = config or EnvConfig(observation="v1")
        if config.phase not in (0, 1):
            raise ValueError("Le protocole PPO grouped couvre les phases 0 et 1.")
        self.suspension = suspension
        super().__init__(config, render_mode=render_mode)
        if self.suspension:
            self.rocket.hull_set = {self.model.geom("hull").id}
        self.sensors = GroupedSensors(self.model, self.rocket, self.barge)

    @override
    def _initialize_simulation(self):
        spec = mujoco.MjSpec.from_file(str(SCENE))
        leg = spec.geom(LEG_NAMES[0])
        self._base_depth = float(-min(leg.fromto[2], leg.fromto[5]) + leg.size[0])
        if self.suspension:
            add_suspension(spec)
        rocket = spec.body("rocket")
        rocket.name = "fusee"
        spec.site("nozzle").name = "moteur"
        rocket.add_site(name="centrale", size=[0.05, 0, 0])
        targets = ("moteur",) * 3 + ("centrale",) * 3
        for name, target, gear in zip(ACTUATORS, targets, np.eye(6), strict=True):
            actuator = spec.add_actuator(
                name=name, target=target, trntype=mujoco.mjtTrn.mjTRN_SITE, gear=gear
            )
            actuator.set_to_motor()
        for name, foot in zip(LEG_NAMES, FEET, strict=True):
            spec.geom(name).name = foot

        rocket.add_site(name="base", pos=[0, 0, -self._base_depth], size=[0.01, 0, 0])

        # Les éléments d'affichage du moteur sont sans masse ni collision.
        rocket.add_geom(
            name="tuyere",
            type=mujoco.mjtGeom.mjGEOM_CYLINDER,
            size=[0.1, 0.15, 0],
            mass=0,
            contype=0,
            conaffinity=0,
            rgba=[0.18, 0.18, 0.18, 1],
        )
        rocket.add_geom(
            name="flamme",
            type=mujoco.mjtGeom.mjGEOM_CAPSULE,
            size=[0.25, 0.5, 0],
            mass=0,
            contype=0,
            conaffinity=0,
            rgba=[1, 0.55, 0.12, 0],
        )
        spec.worldbody.add_camera(
            name="suivi",
            mode=mujoco.mjtCamLight.mjCAMLIGHT_TARGETBODY,
            targetbody="fusee",
            pos=[-18, -18, 10],
        )
        model = spec.compile()
        model.vis.global_.offwidth = max(model.vis.global_.offwidth, self.width)
        model.vis.global_.offheight = max(model.vis.global_.offheight, self.height)
        return model, mujoco.MjData(model)

    @override
    def reset_model(self):
        super().reset_model()
        # Conserve le point de départ tiré par Mathis malgré la profondeur différente des jambes.
        body = self.rocket.body
        self.data.qpos[:3] += (self._base_depth - BASE_DEPTH) * self.data.xmat[body].reshape(3, 3)[:, 2]
        mujoco.mj_forward(self.model, self.data)
        state = self.measure()
        self._phi = reward.potential(self.config, state, self.deck_relative)
        return encode(self.config, state)
