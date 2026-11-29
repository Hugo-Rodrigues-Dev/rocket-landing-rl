"""Phase 2 : barge mobile, réservoir et moteur à seuil d'allumage."""

import gymnasium as gym
import mujoco
import numpy as np

from rocket_hugo.phase1_env import MovingBargeEnv
from rocket_hugo.vertical import GRAVITY

INITIAL_FUEL_KG = 80.0
EXHAUST_SPEED_M_S = 300 * GRAVITY
MIN_THROTTLE_COMMAND = 2 * 0.6 - 1


# Ajoute le carburant à la barge mobile en conservant les mêmes contacts et départs.
class FuelBargeEnv(MovingBargeEnv):
    # Garde une masse à vide et un espace de travail distinct de l'état du vol.
    def __init__(self):
        super().__init__()
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, shape=(22,), dtype=np.float32)
        self._dry_mass = float(self.model.body_mass[self._rocket])
        self._dry_inertia = self.model.body_inertia[self._rocket].copy()
        self._model_workspace = mujoco.MjData(self.model)
        self.fuel_kg = INITIAL_FUEL_KG
        self._thrust_n = 0.0
        self._burn_kg = 0.0

    # Remplit le réservoir avant de remettre le vol et la barge dans leur état initial.
    def reset(self, **kwargs):
        self.fuel_kg = INITIAL_FUEL_KG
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
        return np.append(super()._observation(feet), np.float32(self.fuel_kg / INITIAL_FUEL_KG))

    # Publie le carburant et la poussée effective dans la télémétrie et les rapports.
    def _info(self, outcome):
        return {**super()._info(outcome), "fuel_remaining_kg": self.fuel_kg, "thrust_n": self._thrust_n}
