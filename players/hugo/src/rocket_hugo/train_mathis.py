"""Rejoue la recette d'entraînement de Mathis depuis sa branche isolée."""

from pathlib import Path

import numpy as np

from rocket_mathis import evaluate, train
from rocket_mathis.engine import T_MAX
from rocket_mathis.env import RocketLandingEnv


# Garde les contacts et le reste de la physique de Mathis. La poussée suit l'action du réseau.
class PolicyThrustEnv(RocketLandingEnv):
    # Remplace uniquement les ordres de coupure de la méthode par la poussée choisie par l'agent.
    def step(self, action):
        thrust = T_MAX * (np.clip(action[0], -1.0, 1.0) + 1.0) / 2.0
        command = self.engine.command

        def apply_policy_thrust(_thrust, gimbal):
            command(thrust, gimbal)

        self.engine.command = apply_policy_thrust
        try:
            return super().step(action)
        finally:
            self.engine.command = command


# Réutilise le lanceur et ses environnements parallèles sans modifier la branche de Mathis.
def main():
    train.RUNS_DIR = Path(__file__).resolve().parents[2] / "runs" / "mathis-sans-coupure"
    train.RocketLandingEnv = PolicyThrustEnv
    evaluate.RocketLandingEnv = PolicyThrustEnv
    train.main()


if __name__ == "__main__":
    main()
