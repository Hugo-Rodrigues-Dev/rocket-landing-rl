"""Applique le protocole de Mathis à la géométrie et aux masses de Quentin."""

from dataclasses import replace
from typing import override

import mujoco
import numpy as np

from rocket_mathis.config import EnvConfig
from rocket_mathis.env import BASE_DEPTH, DECK_HALF, RocketLandingEnv
from rocket_mathis.scene import DECK_TOP_Z, FEET
from rocket_quentin.common.env import LEG_NAMES, SCENE_PATH
from rocket_quentin.ppo.contract_v2_env import add_suspension

SCENE = SCENE_PATH.with_name("scene_ppo_grouped.xml")


class GroupedEnv(RocketLandingEnv):
    """Réutilise la dynamique de décision, le reset et la récompense de Mathis."""

    def __init__(
        self,
        config: EnvConfig | None = None,
        *,
        render_mode: str | None = None,
        suspension: bool = False,
    ):
        if config is not None and config.phase not in (0, 1):
            raise ValueError("Le protocole PPO grouped couvre les phases 0 et 1.")
        self.suspension = suspension
        super().__init__(config, render_mode=render_mode)
        if self.suspension:
            self._hull = np.array([self.model.geom("hull").id])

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
        qpos = self.data.qpos
        qpos[:3] += (self._base_depth - BASE_DEPTH) * self.data.xmat[self._body].reshape(3, 3)[:, 2]
        mujoco.mj_forward(self.model, self.data)
        state = self._measure()
        self._phi = self._potential(state)
        return self._get_obs(state)

    @override
    def _outcome(self, events, state):
        if self.suspension and state.feet.all():
            mujoco.mj_fwdPosition(self.model, self.data)
            feet, crash, water = self._contacts()
            state = replace(state, feet=feet)
            events = {"crash": events["crash"] or crash, "water": events["water"] or water}
        return super()._outcome(events, state)

    @override
    def _feet_on_deck(self):
        # Mathis mesure le bas de sphères. Ici, chaque pied est le bout inférieur d'une capsule.
        axes = self.data.geom_xmat[self._feet].reshape(-1, 3, 3)[:, :, 2]
        radii, half_lengths = self.model.geom_size[self._feet, :2].T
        offsets = (np.sign(axes[:, 2]) * half_lengths)[:, None] * axes
        tips = self.data.geom_xpos[self._feet] - offsets - self.data.xpos[self._barge_body]
        over_deck = np.abs(tips[:, :2]).max(axis=1) <= DECK_HALF
        return over_deck & (tips[:, 2] - radii - DECK_TOP_Z < 0.01)
