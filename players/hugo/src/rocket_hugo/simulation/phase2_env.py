"""Phase 2 : barge mobile, réservoir et moteur à seuil d'allumage."""

from xml.etree import ElementTree as ET

import gymnasium as gym
import mujoco
import numpy as np

from rocket_hugo.simulation.env import FEET
from rocket_hugo.simulation.phase1_env import MovingBargeEnv
from rocket_hugo.simulation.vertical import CONTROL_DT_S, GRAVITY, MAX_DECISIONS

INITIAL_FUEL_KG = 80.0
EXHAUST_SPEED_M_S = 300 * GRAVITY
MIN_THROTTLE_COMMAND = 2 * 0.6 - 1
RCS_LIMIT_N_M = np.array((1_000.0, 1_000.0, 100.0))
SUSPENDED_FOOT_MASS_KG = 8.0


# Ajoute le carburant à la barge mobile en conservant les mêmes contacts et départs.
class FuelBargeEnv(MovingBargeEnv):
    initial_fuel_kg = INITIAL_FUEL_KG

    # Garde une masse à vide et un espace de travail distinct de l'état du vol.
    def __init__(self):
        super().__init__()
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, shape=(22,), dtype=np.float32)
        self._dry_mass = float(self.model.body_mass[self._rocket])
        self._dry_inertia = self.model.body_inertia[self._rocket].copy()
        self._model_workspace = mujoco.MjData(self.model)
        self.fuel_kg = self.initial_fuel_kg
        self._thrust_n = 0.0
        self._burn_kg = 0.0

    # Remplit le réservoir avant de remettre le vol et la barge dans leur état initial.
    def reset(self, **kwargs):
        self.fuel_kg = self.initial_fuel_kg
        self._thrust_n = self._burn_kg = 0.0
        self._update_mass()
        return super().reset(**kwargs)

    # Représente le carburant avec le même centre et la même répartition que la masse sèche.
    def _update_mass(self):
        mass = self._dry_mass + self.fuel_kg
        self.model.body_mass[self._rocket] = mass
        self.model.body_inertia[self._rocket] = self._dry_inertia * (mass / self._dry_mass)
        mujoco.mj_setConst(self.model, self._model_workspace)

    # Coupe le moteur si la demande est inférieure à 60 % ou si le réservoir est vide.
    def _requested_thrust(self, command):
        self._thrust_n = 0.0
        if command < MIN_THROTTLE_COMMAND or self.fuel_kg <= 0:
            return 0.0
        return super()._requested_thrust(command)

    # Calcule la masse consommée et applique l'impulsion disponible pendant ce sous-pas.
    def _apply_force(self, local_force):
        requested = float(np.linalg.norm(local_force))
        dt = self.model.opt.timestep
        burn = requested * dt / EXHAUST_SPEED_M_S
        self._burn_kg = min(self.fuel_kg, burn)
        # Si le réservoir s'épuise en cours de sous-pas, intègre une poussée sur sa fraction alimentée.
        self._thrust_n = self._burn_kg * EXHAUST_SPEED_M_S / dt
        if self._burn_kg < burn:
            local_force = local_force * (self._burn_kg / burn)
        super()._apply_force(local_force)

    # Décompte le carburant seulement si le sous-pas a été joué, puis actualise l'inertie.
    def _advance_physics(self):
        super()._advance_physics()
        if self._burn_kg:
            self.fuel_kg -= self._burn_kg
            self._update_mass()

    # Ajoute la fraction mesurable de carburant, en dernière position.
    def _observation(self, feet):
        return np.append(super()._observation(feet), np.float32(self.fuel_kg / self.initial_fuel_kg))

    # Publie le carburant et la poussée effective dans la télémétrie et les rapports.
    def _info(self, outcome):
        return {**super()._info(outcome), "fuel_remaining_kg": self.fuel_kg, "thrust_n": self._thrust_n}


class ContractFuelBargeEnv(FuelBargeEnv):
    """Réservoir et RCS du contrat v2 avec pieds amortis, dès la phase 2."""

    initial_fuel_kg = 50.0

    def __init__(self):
        super().__init__()
        self.action_space = gym.spaces.Box(-1, 1, shape=(6,), dtype=np.float32)
        self._suspension_joints = [self.model.joint(f"{name}_suspension").id for name in FEET]
        self._suspension_vel = self.model.jnt_dofadr[self._suspension_joints]

    def _configure_rocket(self, rocket):
        # Répartit la masse sèche entre le corps et les quatre pieds coulissants.
        inertial = rocket.find("inertial")
        body_mass = float(inertial.get("mass")) - len(FEET) * SUSPENDED_FOOT_MASS_KG
        inertial.set("mass", str(body_mass))
        for name in FEET:
            foot = rocket.find(f"geom[@name='{name}']")
            rocket.remove(foot)
            # Laisse le pied au-dessous du support même à la compression maximale.
            leg = rocket.find(f"geom[@name='leg_{name.removeprefix('foot_')}']")
            leg.set("fromto", leg.get("fromto").rsplit(" ", 1)[0] + " -4.9")
            slider = ET.SubElement(rocket, "body", name=f"{name}_slider", pos=foot.attrib.pop("pos"))
            ET.SubElement(
                slider,
                "joint",
                name=f"{name}_suspension",
                type="slide",
                axis="0 0 -1",
                limited="true",
                range="-0.30 0",
                stiffness="35000",
                springref="0.02",
                damping="6000",
                armature="1",
            )
            foot.set("mass", str(SUSPENDED_FOOT_MASS_KG))
            slider.append(foot)

    def _foot_vertical_speed(self, index, point):
        slide_speed = self.data.qvel[self._suspension_vel[index]]
        axis_z = self.data.xaxis[self._suspension_joints[index], 2]
        return super()._foot_vertical_speed(index, point) + axis_z * slide_speed

    def reset(self, **kwargs):
        self._rcs_torque = np.zeros(3)
        self._ignitions = 0
        self._engine_on = False
        self._touched_by_deadline = False
        return super().reset(**kwargs)

    def _set_auxiliary_action(self, action):
        self._rcs_torque = RCS_LIMIT_N_M * action

    def _apply_force(self, local_force):
        super()._apply_force(local_force)
        rotation = self.data.xmat[self._rocket].reshape(3, 3)
        self.data.xfrc_applied[self._rocket, 3:] += rotation @ self._rcs_torque
        firing = self._thrust_n > 0
        self._ignitions += int(firing and not self._engine_on)
        self._engine_on = firing

    def _decision_limit(self):
        if self._decisions <= MAX_DECISIONS and self._impact_speed is not None:
            self._touched_by_deadline = True
        return MAX_DECISIONS + (round(2 / CONTROL_DT_S) if self._touched_by_deadline else 0)

    def _info(self, outcome):
        return {
            **super()._info(outcome),
            "ignitions": self._ignitions,
            "fuel_capacity_kg": self.initial_fuel_kg,
        }
