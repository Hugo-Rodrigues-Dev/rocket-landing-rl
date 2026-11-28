"""Reproduit l'expérience PPO et SAC résiduelle de phase 0."""

from argparse import ArgumentParser
from collections import Counter
from json import dumps, loads
from pathlib import Path
from statistics import mean, median

import numpy as np
import torch
import wandb
from stable_baselines3 import PPO, SAC
from stable_baselines3.common.callbacks import BaseCallback

from rocket_quentin.common.evaluation import CONTRACT_SEEDS
from rocket_quentin.residual.phase0 import DEVELOPMENT_SEEDS, RESIDUAL_SCALE, ResidualPhase0

ALGORITHMS = {"ppo": PPO, "sac": SAC}
ALGORITHM_SETTINGS = {
    "ppo": {"n_steps": 512, "batch_size": 128, "n_epochs": 5},
    "sac": {"batch_size": 128, "learning_starts": 1024, "train_freq": 4, "gradient_steps": 1},
}


class Snapshots(BaseCallback):
    def __init__(self, directory: Path):
        super().__init__()
        self.directory = directory

    def _on_rollout_start(self) -> None:
        if self.num_timesteps % 2048 == 0:
            self.model.save(self.directory / f"step-{self.num_timesteps:07d}.zip")

    def _on_step(self) -> bool:
        return True


def evaluate(policy, seeds: range) -> dict:
    env = ResidualPhase0()
    episodes = []
    try:
        for seed in seeds:
            observation, _ = env.reset(seed=seed)
            rewards = correction = 0.0
            decisions = 0
            while True:
                observation, reward, terminated, truncated, info = env.step(policy(observation))
                decisions += 1
                rewards += reward
                correction += info["correction_norm"]
                if terminated or truncated:
                    break
            episodes.append(
                {"seed": seed, **info, "return": rewards, "mean_correction": correction / decisions}
            )
    finally:
        env.close()

    outcomes = Counter(item["outcome"] for item in episodes)
    landed = [item for item in episodes if item["outcome"] == "landed"]
    contacts = [item for item in episodes if "impact_speed_m_s" in item]
    return {
        "episode_count": len(episodes),
        "landed": outcomes["landed"],
        "outcomes": dict(outcomes),
        "median_distance_m": median(item["distance_to_center_m"] for item in landed) if landed else None,
        "mean_impact_speed_m_s": mean(item["impact_speed_m_s"] for item in contacts) if contacts else None,
        "mean_impact_tilt_deg": mean(item["impact_tilt_deg"] for item in contacts) if contacts else None,
        "mean_return": mean(item["return"] for item in episodes),
        "mean_correction": mean(item["mean_correction"] for item in episodes),
        "episodes": episodes,
    }


def save_report(path: Path, report: dict) -> None:
    path.write_text(dumps(report, indent=2) + "\n", encoding="utf-8")


def train(args) -> dict:
    args.out.mkdir(parents=True)
    settings = {
        "gamma": 0.995,
        "learning_rate": 3e-4,
        "policy_kwargs": {"net_arch": [32, 32]},
        **ALGORITHM_SETTINGS[args.algo],
    }
    config = {
        "algo": args.algo,
        "seed": args.seed,
        "steps": args.steps,
        "residual_scale": RESIDUAL_SCALE.tolist(),
        **settings,
    }
    save_report(args.out / "config.json", config)
    env = ResidualPhase0()
    try:
        model = ALGORITHMS[args.algo]("MlpPolicy", env, seed=args.seed, device="cpu", **settings)
        with wandb.init(
            project="rocket-landing-rl",
            group="quentin",
            tags=["phase0", args.algo, "residual"],
            name=f"residual-{args.algo}-s{args.seed}",
            mode=args.wandb,
            dir=str(args.out),
            config=config,
        ) as run:
            model.learn(total_timesteps=args.steps, callback=Snapshots(args.out))
            model.save(args.out / "model.zip")
            report = evaluate(lambda obs: model.predict(obs, deterministic=True)[0], DEVELOPMENT_SEEDS)
            run.log({k: v for k, v in report.items() if isinstance(v, int | float)}, step=model.num_timesteps)
    finally:
        env.close()
    result = {**config, "actual_steps": model.num_timesteps, **report}
    save_report(args.out / "development.json", result)
    return result


def select_model(candidates: list[Path], algo: str) -> Path:
    results = []
    for directory in candidates:
        report = loads((directory / "development.json").read_text(encoding="utf-8"))
        if report["algo"] != algo or [row["seed"] for row in report["episodes"]] != list(DEVELOPMENT_SEEDS):
            raise ValueError(f"Rapport de développement incompatible : {directory}")
        distance = report["median_distance_m"]
        precision = float("inf") if distance is None else distance
        results.append((-report["landed"], precision, report["seed"], directory))
    return min(results)[-1] / "model.zip"


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    training = commands.add_parser("train", help="entraîne un réseau résiduel")
    training.add_argument("--algo", choices=ALGORITHMS, required=True)
    training.add_argument("--seed", type=int, required=True)
    training.add_argument("--steps", type=int, default=8192)
    training.add_argument("--out", type=Path, required=True)
    training.add_argument("--wandb", choices=("offline", "disabled"), default="offline")

    replay = commands.add_parser("evaluate", help="évalue le pilote seul ou une politique résiduelle")
    replay.add_argument("--algo", choices=("pilot", *ALGORITHMS), required=True)
    source = replay.add_mutually_exclusive_group()
    source.add_argument("--model", type=Path)
    source.add_argument("--candidates", type=Path, nargs="+")
    replay.add_argument("--split", choices=("development", "official"), default="development")
    replay.add_argument("--out", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)

    if args.command == "train":
        if not 0 <= args.seed < 1000 or args.steps <= 0 or args.steps % 512:
            parser.error("La graine doit être entre 0 et 999 et le budget un multiple positif de 512.")
        report = train(args)
    else:
        if (args.algo == "pilot") == bool(args.model or args.candidates):
            parser.error("Indique un modèle ou des candidats pour PPO et SAC, ou utilise le pilote seul.")
        model_path = select_model(args.candidates, args.algo) if args.candidates else args.model
        seeds = CONTRACT_SEEDS if args.split == "official" else DEVELOPMENT_SEEDS
        if model_path is not None:
            model = ALGORITHMS[args.algo].load(model_path, device="cpu")
            metrics = evaluate(lambda obs: model.predict(obs, deterministic=True)[0], seeds)
        else:
            metrics = evaluate(lambda obs: np.zeros(3), seeds)
        report = {"algo": args.algo, "split": args.split, "model": str(model_path) if model_path else None}
        report.update(metrics)
        if args.out:
            save_report(args.out, report)
    print(dumps({key: value for key, value in report.items() if key != "episodes"}, indent=2))


if __name__ == "__main__":
    main()
