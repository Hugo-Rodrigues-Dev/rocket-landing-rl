"""Affinage PPO en vol complet, avec RCS dès le début de la phase 2."""

import argparse
import sys
from io import BytesIO
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.logger import HumanOutputFormat, Logger
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import SubprocVecEnv

from rocket_common.tracking import RunInfo, start_trackers
from rocket_mathis.env.observation import LAYOUTS
from rocket_quentin.ppo.contract_v2_env import ContractV2TerminalEnv
from rocket_quentin.ppo.settling_env import BASE_OBSERVATIONS
from rocket_quentin.ppo.settling_policy import warm_start
from rocket_quentin.ppo.terminal_experiment import flights, summarise, write_json
from rocket_quentin.tracking import (
    TRAINING_TAG,
    add_wandb_argument,
    configure_wandb,
    evaluation_metrics,
    log_training_checkpoint,
)

PROBE_SEEDS = range(5400, 5440)


class FullFlightReward(gym.Wrapper):
    """Potentiel de guidage du PPO grouped et coût de carburant du transfert de phase 2."""

    def __init__(self):
        env = ContractV2TerminalEnv(2, suspension=True, auto_cut=False, context=False)
        super().__init__(env)
        self.guidance = env.guidance

    def _potential(self, obs):
        state = LAYOUTS["v1"].decode(obs[:BASE_OBSERVATIONS])
        config = self.guidance.reward
        return float(
            -config.w_vel * np.linalg.norm(state["velocity_error"])
            - config.w_pos * np.linalg.norm(state["position"])
            - config.w_tilt * np.arccos(np.clip(state["z_axis"][2], -1, 1))
            - config.w_omega * np.linalg.norm(state["angular_velocity"])
            + config.w_feet * state["feet"].sum()
        )

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.potential = self._potential(obs)
        self.fuel = info["fuel_remaining_kg"]
        return obs, info

    def step(self, action):
        obs, _, terminated, truncated, info = self.env.step(action)
        potential = self._potential(obs)
        fuel = info["fuel_remaining_kg"]
        reward = self.guidance.reward.gamma * potential - self.potential - (self.fuel - fuel)
        self.potential, self.fuel = potential, fuel
        outcome = info["outcome"]
        if outcome == "landed":
            proximity = max(0, 1 - info["distance_to_center_m"] / 7.5)
            reward += self.guidance.reward.landed_reward + self.guidance.reward.precision_bonus * proximity
            reward += 8 * int(not self.env.engine_on)
        elif outcome == "hard_landing":
            excess = info["impact_speed_m_s"] - 2
            reward += max(
                self.guidance.reward.failure_reward,
                self.guidance.hard_landing_reward + self.guidance.hard_landing_slope * excess,
            )
        elif terminated or truncated:
            reward += self.guidance.reward.failure_reward
        info["is_success"] = outcome == "landed"
        return obs, float(reward), terminated, truncated, info


def make_env():
    torch.set_num_threads(1)
    return Monitor(FullFlightReward())


class Probe(BaseCallback):
    def __init__(self, out, interval, trackers):
        super().__init__()
        self.out, self.interval, self.trackers = out, interval, trackers
        self.last = 0
        self.best = None
        self.history = []

    def _on_step(self):
        return True

    def _on_training_start(self):
        self._measure()

    def _on_rollout_start(self):
        if self.num_timesteps - self.last >= self.interval:
            self._measure()

    def _on_training_end(self):
        if self.num_timesteps != self.last:
            self._measure()

    def _measure(self):
        self.last = self.num_timesteps
        rows, _ = flights(
            self.model,
            PROBE_SEEDS,
            2,
            False,
            batch_size=20,
            physics="suspended",
            contract_v2=True,
        )
        metrics = summarise(rows)
        self.history.append({"steps": self.last, **metrics})
        write_json(self.out / "development.json", self.history)
        distance = metrics["precision_median_m"]
        rank = (
            metrics["success_rate"],
            metrics["motor_off_on_landing"],
            -distance if distance is not None else -float("inf"),
        )
        if self.last:
            snapshot = self.out / f"step-{self.last}.zip"
            self.model.save(snapshot)
            if self.best is None or rank > self.best:
                self.best = rank
                self.model.save(self.out / "best_model.zip")
                write_json(self.out / "best_development.json", self.history[-1])
        eval_metrics = evaluation_metrics(metrics, "eval/")
        for tracker in self.trackers:
            tracker.writer().write(eval_metrics, {}, self.last)
        print(f"Développement à {self.last} décisions: {metrics['outcomes']}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=1_300_000)
    parser.add_argument("--envs", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--probe-every", type=int, default=65_536)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    add_wandb_argument(parser)
    args = parser.parse_args()
    if args.steps < 1 or args.envs < 2 or args.probe_every < 1 or args.learning_rate <= 0:
        parser.error("Budget, intervalle et taux positifs, au moins deux environnements.")
    if not 0 <= args.seed < 1000 or args.seed + args.envs > 1000:
        parser.error("Les graines de collecte doivent rester entre 0 et 999.")

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    relay = PPO.load(args.reference, device="cpu")
    source = PPO.load(BytesIO(relay.terminal_approach_checkpoint), device="cpu")
    if source.action_space.shape != (3,) or source.observation_space.shape != (BASE_OBSERVATIONS,):
        raise ValueError("Le premier agent doit avoir trois sorties et l’observation grouped standard.")
    settings = {
        "n_steps": source.n_steps,
        "batch_size": source.batch_size,
        "n_epochs": source.n_epochs,
        "gamma": source.gamma,
        "gae_lambda": source.gae_lambda,
        "clip_range": source.clip_range(1.0),
        "ent_coef": source.ent_coef,
        "learning_rate": args.learning_rate,
    }
    config = {
        **settings,
        "algorithm": "PPO",
        "architecture": "grouped",
        "phase": 2,
        "seed": args.seed,
        "source": str(args.reference),
        "steps_requested": args.steps,
        "n_envs": args.envs,
        "device": "cpu",
        "physics": "suspended",
        "simulator_protocol": "contract-v2",
        "motor": "free",
        "fuel_cost_per_kg": 1,
        "probe_seeds": [PROBE_SEEDS.start, PROBE_SEEDS.stop - 1],
        "probe_every": args.probe_every,
        "observations": BASE_OBSERVATIONS,
        "rcs_warm_start_log_std": -2.3,
    }
    args.out.mkdir(parents=True)
    write_json(args.out / "config.json", config)
    info = RunInfo(
        args.out.name,
        args.out.resolve(),
        config,
        "quentin",
        [TRAINING_TAG, "ppo", "phase2", "rcs", "full-flight"],
    )
    trackers = start_trackers(["wandb"], info, args.out.parent, wandb=configure_wandb(args.wandb))
    vector_env = None
    try:
        vector_env = SubprocVecEnv([make_env] * args.envs, start_method="spawn")
        vector_env.seed(args.seed)
        model = PPO(
            "MlpPolicy",
            vector_env,
            seed=args.seed,
            device="cpu",
            policy_kwargs=source.policy_kwargs,
            **settings,
        )
        warm_start(model, source)
        obs, _ = ContractV2TerminalEnv(2, suspension=True, auto_cut=False, context=False).reset(seed=5399)
        original = source.predict(obs, deterministic=True)[0]
        initial = model.predict(obs, deterministic=True)[0]
        np.testing.assert_allclose(initial[:3], original, atol=1e-6, rtol=0)
        np.testing.assert_array_equal(initial[3:], np.zeros(3))
        print("Initialisation vérifiée: trois commandes d'origine, RCS neutre.", flush=True)
        model.terminal_auto_cut = False
        model.terminal_hz = 10
        model.save(args.out / "initial.zip")
        model.set_logger(
            Logger(None, [HumanOutputFormat(sys.stdout), *(tracker.writer() for tracker in trackers)])
        )
        probe = Probe(args.out, args.probe_every, trackers)
        model.learn(args.steps, callback=probe)
        model.save(args.out / "final.zip")
        write_json(
            args.out / "training-result.json",
            {
                "trained_steps": model.num_timesteps,
                "selected": probe.best and "best_model.zip",
            },
        )
        for tracker in trackers:
            log_training_checkpoint(tracker.run, args.out / "best_model.zip", args.out / "final.zip")
            for filename in (
                "config.json",
                "development.json",
                "best_development.json",
                "training-result.json",
            ):
                tracker.artifact((args.out / filename).resolve())
    finally:
        if vector_env is not None:
            vector_env.close()
        for tracker in trackers:
            tracker.finish()


if __name__ == "__main__":
    main()
