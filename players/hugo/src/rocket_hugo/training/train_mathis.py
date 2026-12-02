"""Rejoue l'entraînement de Mathis avec une poussée commandée après contact."""

from functools import partial
from importlib.util import find_spec
from pathlib import Path

import numpy as np
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import SubprocVecEnv

from rocket_hugo.simulation.vertical import MAX_THRUST_N
from rocket_mathis.env import RocketLandingEnv

RUNS_DIR = Path(__file__).resolve().parents[3] / "runs" / "mathis-sans-coupure"


# Garde les contacts et le reste de la physique de Mathis. La poussée suit l'action du réseau.
class PolicyThrustEnv(RocketLandingEnv):
    def __init__(self, config=None):
        super().__init__(config)
        if self.config.phase >= 2:
            raise ValueError("Cette ablation est prévue pour les phases 0 et 1, sans suivi du carburant.")

    # Remplace uniquement les ordres de coupure de la méthode par la poussée choisie par l'agent.
    def step(self, action):
        thrust = MAX_THRUST_N * (np.clip(action[0], -1.0, 1.0) + 1.0) / 2.0
        command = self.engine.command

        def apply_policy_thrust(_thrust, gimbal, *auxiliary):
            command(thrust, gimbal, *auxiliary)

        self.engine.command = apply_policy_thrust
        try:
            return super().step(action)
        finally:
            self.engine.command = command


def make_training_env(env_config, jump_start, handover_floor, monitor=False):
    env = PolicyThrustEnv(env_config)
    if jump_start:
        from rocket_mathis.rl.jumpstart import JumpStart

        env = JumpStart(env, floor=handover_floor)
    return Monitor(env) if monitor else env


def _legacy_worker(factory):
    from rocket_mathis import train

    train.RocketLandingEnv = PolicyThrustEnv
    return factory()


def _legacy_subprocess_env(factories):
    return SubprocVecEnv([partial(_legacy_worker, factory) for factory in factories])


def main():
    if find_spec("rocket_mathis.rl") is None:
        from rocket_mathis import evaluate, train

        train.RUNS_DIR = RUNS_DIR
        train.RocketLandingEnv = evaluate.RocketLandingEnv = PolicyThrustEnv
        train.SubprocVecEnv = _legacy_subprocess_env
        train.main()
        return

    from rocket_mathis.evaluation import evaluate
    from rocket_mathis.rl import train

    config = train.parse_args()
    if config.env.has_fuel:
        raise SystemExit("Cette ablation est prévue pour les phases 0 et 1, sans suivi du carburant.")
    train.RUNS_DIR = RUNS_DIR
    train.RocketLandingEnv = PolicyThrustEnv
    train.make_training_env = make_training_env
    evaluate.RocketLandingEnv = PolicyThrustEnv
    train.Training(config).run()


if __name__ == "__main__":
    main()
