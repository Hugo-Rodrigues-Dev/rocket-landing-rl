"""Entraîne et évalue le PPO direct avec cône d'approche, en phase 0."""

from argparse import ArgumentParser
from collections import deque
from json import dumps
from math import isfinite
from pathlib import Path

import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

from rocket_quentin.common.evaluation import COMPARISON_SEEDS, CONTRACT_SEEDS, evaluate_policy
from rocket_quentin.ppo.approach_env import BAND_WIDTH, CONTROL_INTERVAL_S, GAMMA, ApproachEnv
from rocket_quentin.tracking import (
    TRAINING_TAG,
    add_wandb_argument,
    configure_wandb,
    log_training_checkpoint,
    track_evaluation,
)

SETTINGS = {
    "n_steps": 1024,
    "batch_size": 256,
    "n_epochs": 10,
    "learning_rate": 3e-4,
    "gamma": GAMMA,
    "gae_lambda": 0.95,
    "clip_range": 0.2,
    "ent_coef": 0.005,
    "policy_kwargs": {"net_arch": [256, 256], "log_std_init": -0.5},
}


def evaluate(model, seeds):
    return evaluate_policy(
        lambda obs: model.predict(obs, deterministic=True)[0], seeds, env_factory=ApproachEnv
    )


class ApproachCurriculum(BaseCallback):
    def __init__(self, out, run, interval):
        super().__init__()
        self.out = out
        self.run = run
        self.interval = interval
        self.recent = deque(maxlen=100)
        self.ceiling = 0.0
        self.promotions = []
        self.probes = []
        self.best = None

    def _on_step(self):
        for done, info in zip(self.locals["dones"], self.locals["infos"], strict=True):
            if (
                done
                and info["start_ceiling"] == self.ceiling
                and info["start_difficulty"] >= self.ceiling - BAND_WIDTH
            ):
                self.recent.append(info["outcome"] == "landed")
        if self.ceiling < 1 and len(self.recent) == self.recent.maxlen and sum(self.recent) >= 80:
            self.ceiling = round(self.ceiling + BAND_WIDTH, 1)
            self.training_env.env_method("set_start_difficulty", self.ceiling)
            self.promotions.append({"steps": self.num_timesteps, "ceiling": self.ceiling})
            (self.out / "curriculum.json").write_text(dumps(self.promotions, indent=2), encoding="utf-8")
            self.recent.clear()
            print(f"{self.num_timesteps} décisions | difficulté {self.ceiling:.1f}", flush=True)
        return True

    def _on_rollout_start(self):
        if self.num_timesteps and self.num_timesteps % self.interval == 0:
            self._probe()

    def _on_training_end(self):
        self._probe()

    def _probe(self):
        result = evaluate(self.model, COMPARISON_SEEDS)
        record = {"steps": self.num_timesteps, "ceiling": self.ceiling, **result}
        self.probes.append(record)
        (self.out / "probes.json").write_text(dumps(self.probes, indent=2), encoding="utf-8")
        self.run.log(
            {
                "curriculum/difficulty": self.ceiling,
                "eval/success_rate": result["success_rate"],
                "eval/soft_contacts": result["soft_contacts"],
            },
            step=self.num_timesteps,
        )
        print(f"{self.num_timesteps} décisions | départs complets : {result['outcomes']}", flush=True)
        distance = result["precision_median_m"]
        score = (result["success_rate"], result["soft_contacts"], -distance if distance is not None else -100)
        if self.best is None or score > self.best:
            self.best = score
            self.model.save(self.out / "best.zip")
            (self.out / "best.json").write_text(dumps(record, indent=2), encoding="utf-8")


def make_env():
    return ApproachEnv(0.0, mixed=True)


def train(args):
    import wandb

    args.out.mkdir(parents=True)
    policy_kwargs = {**SETTINGS["policy_kwargs"], "log_std_init": args.initial_log_std}
    settings = {**SETTINGS, "policy_kwargs": policy_kwargs}
    config = {
        **settings,
        "steps": args.steps,
        "seed": args.seed,
        "envs": args.envs,
        "decision_interval_s": CONTROL_INTERVAL_S,
        "probe_interval": args.probe_every,
    }
    (args.out / "config.json").write_text(dumps(config, indent=2), encoding="utf-8")
    factories = [make_env] * args.envs
    env = DummyVecEnv(factories) if args.envs == 1 else SubprocVecEnv(factories, start_method="spawn")
    try:
        with wandb.init(
            project="rocket-landing-rl",
            group="quentin",
            job_type="training",
            tags=[TRAINING_TAG, "phase0", "ppo", "direct", "cone"],
            name=args.out.name,
            dir=str(args.out.resolve()),
            mode=configure_wandb(args.wandb),
            config=config,
        ) as run:
            model = PPO("MlpPolicy", env, seed=args.seed, device="cpu", **settings)
            model.learn(args.steps, callback=ApproachCurriculum(args.out, run, args.probe_every))
            model.save(args.out / "final.zip")
            log_training_checkpoint(run, args.out / "best.zip", args.out / "final.zip")
    finally:
        env.close()


def main():
    parser = ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    learning = commands.add_parser("train")
    learning.add_argument("--out", type=Path, required=True)
    learning.add_argument("--seed", type=int, required=True)
    learning.add_argument("--envs", type=int, default=4)
    learning.add_argument("--steps", type=int, default=1_499_136)
    learning.add_argument("--probe-every", type=int, default=102_400)
    learning.add_argument("--initial-log-std", type=float, default=SETTINGS["policy_kwargs"]["log_std_init"])
    add_wandb_argument(learning)
    testing = commands.add_parser("evaluate")
    testing.add_argument("model", type=Path)
    testing.add_argument("--split", choices=("development", "official"), default="development")
    testing.add_argument("--out", type=Path)
    add_wandb_argument(testing, evaluation=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.command == "train":
        if not 0 < args.envs or not 0 <= args.seed or args.seed + args.envs > 1000:
            parser.error("La plage des graines de collecte doit rester entre 0 et 999.")
        if not isfinite(args.initial_log_std):
            parser.error("Le logarithme de l’écart-type initial doit être fini.")
        rollout = args.envs * SETTINGS["n_steps"]
        if any(value <= 0 or value % rollout for value in (args.steps, args.probe_every)):
            parser.error(f"Les budgets doivent être des multiples positifs de {rollout} décisions.")
        train(args)
    else:
        seeds = CONTRACT_SEEDS if args.split == "official" else COMPARISON_SEEDS
        result = evaluate(PPO.load(args.model, device="cpu"), seeds)
        if args.out:
            args.out.write_text(dumps(result, indent=2), encoding="utf-8")
        print(dumps(result, indent=2))
        track_evaluation(
            f"{args.model.stem}-approach-{args.split}",
            result,
            algorithm="ppo",
            mode=args.wandb,
            config={"model": str(args.model), "phase": 0, "split": args.split},
            out=args.out,
        )


if __name__ == "__main__":
    main()
