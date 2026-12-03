"""Entraîne et évalue des politiques PPO et SAC résiduelles."""

from argparse import ArgumentParser
from collections import Counter
from json import dumps, loads
from math import isfinite
from pathlib import Path
from statistics import mean, median

import numpy as np
import torch
from stable_baselines3 import PPO, SAC
from stable_baselines3.common.callbacks import BaseCallback

from rocket_quentin.common.env import ACTION_SIZES, OBSERVATION_SIZES
from rocket_quentin.common.evaluation import CONTRACT_SEEDS
from rocket_quentin.residual.phase0 import DEVELOPMENT_SEEDS, ResidualPhase0
from rocket_quentin.tracking import (
    TRAINING_TAG,
    add_wandb_argument,
    configure_wandb,
    log_training_checkpoint,
    track_evaluation,
)

ALGORITHMS = {"ppo": PPO, "sac": SAC}
EVALUATION_SPLITS = {
    "development": DEVELOPMENT_SEEDS,
    "transfer": range(24800, 24900),
    "refinement": range(24900, 25000),
    "official": CONTRACT_SEEDS,
}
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


def evaluate(
    policy, seeds: range, direct_share: float = 0.0, *, phase: int = 0, policy_phase: int = 0
) -> dict:
    env = ResidualPhase0(direct_share, phase=phase, policy_phase=policy_phase)
    measure_rcs = phase == policy_phase == 4 and direct_share < 1.0
    episodes = []
    try:
        for seed in seeds:
            observation, _ = env.reset(seed=seed)
            rewards = correction = 0.0
            decisions = 0
            rcs_delta = np.zeros(3) if measure_rcs else None
            while True:
                observation, reward, terminated, truncated, info = env.step(policy(observation))
                decisions += 1
                rewards += reward
                correction += info["correction_norm"] or 0.0
                if rcs_delta is not None:
                    rcs_delta += info["abs_rcs_delta_nm"]
                if terminated or truncated:
                    break
            mean_correction = correction / decisions if direct_share < 1.0 else None
            episode = {"seed": seed, **info, "return": rewards, "mean_correction": mean_correction}
            if rcs_delta is not None:
                episode["mean_abs_rcs_delta_nm"] = (rcs_delta / decisions).tolist()
            episodes.append(episode)
    finally:
        env.close()

    outcomes = Counter(item["outcome"] for item in episodes)
    landed = [item for item in episodes if item["outcome"] == "landed"]
    contacts = [item for item in episodes if "impact_speed_m_s" in item]
    result = {
        "episode_count": len(episodes),
        "landed": outcomes["landed"],
        "outcomes": dict(outcomes),
        "median_distance_m": median(item["distance_to_center_m"] for item in landed) if landed else None,
        "mean_impact_speed_m_s": mean(item["impact_speed_m_s"] for item in contacts) if contacts else None,
        "mean_impact_tilt_deg": mean(item["impact_tilt_deg"] for item in contacts) if contacts else None,
        "mean_return": mean(item["return"] for item in episodes),
        "mean_correction": mean(item["mean_correction"] for item in episodes) if direct_share < 1.0 else None,
        "episodes": episodes,
    }
    if phase >= 2:
        result["fuel_remaining_mean_kg"] = (
            mean(item["fuel_remaining_kg"] for item in landed) if landed else None
        )
    if measure_rcs:
        result["mean_abs_rcs_delta_nm"] = np.mean(
            [item["mean_abs_rcs_delta_nm"] for item in episodes], axis=0
        ).tolist()
    return result


def save_report(path: Path, report: dict) -> None:
    path.write_text(dumps(report, indent=2) + "\n", encoding="utf-8")


def train(args) -> dict:
    import wandb

    args.out.mkdir(parents=True)
    settings = {
        "gamma": 0.995,
        "learning_rate": args.learning_rate if args.learning_rate is not None else 3e-4,
        "policy_kwargs": {"net_arch": [32, 32]},
        **ALGORITHM_SETTINGS[args.algo],
    }
    config = {
        "algo": args.algo,
        "seed": args.seed,
        "steps": args.steps,
        "phase": args.phase,
        "direct_share": args.direct_share,
    }
    if args.resume is not None:
        config["resume"] = str(args.resume)
        if args.learning_rate is not None:
            config["learning_rate"] = args.learning_rate
    else:
        config.update(settings)
    env = ResidualPhase0(args.direct_share, phase=args.phase, policy_phase=args.phase)
    try:
        config["residual_scale"] = env.residual_scale.tolist()
        save_report(args.out / "config.json", config)
        algorithm = ALGORITHMS[args.algo]
        if args.resume is not None:
            overrides = {"learning_rate": args.learning_rate} if args.learning_rate is not None else {}
            model = algorithm.load(args.resume, env=env, device="cpu", seed=args.seed, **overrides)
        else:
            model = algorithm("MlpPolicy", env, seed=args.seed, device="cpu", **settings)
        with wandb.init(
            project="rocket-landing-rl",
            group="quentin",
            job_type="training",
            tags=[TRAINING_TAG, f"phase{args.phase}", args.algo, "residual"],
            name=f"residual-p{args.phase}-{args.algo}-direct{args.direct_share:g}-s{args.seed}",
            mode=configure_wandb(args.wandb),
            dir=str(args.out),
            config=config,
        ) as run:
            model.learn(total_timesteps=args.steps, callback=Snapshots(args.out))
            model.save(args.out / "model.zip")
            log_training_checkpoint(run, args.out / "model.zip")
            report = evaluate(
                lambda obs: model.predict(obs, deterministic=True)[0],
                DEVELOPMENT_SEEDS,
                args.direct_share,
                phase=args.phase,
                policy_phase=args.phase,
            )
            run.log({k: v for k, v in report.items() if isinstance(v, int | float)}, step=model.num_timesteps)
    finally:
        env.close()
    result = {**config, "actual_steps": model.num_timesteps, **report}
    save_report(args.out / "development.json", result)
    return result


def select_model(
    candidates: list[Path],
    algo: str,
    direct_share: float,
    checkpoint_steps: list[int] | None,
    policy_phase: int,
) -> tuple[Path, list[dict]]:
    results = []
    for directory in candidates:
        report = loads((directory / "development.json").read_text(encoding="utf-8"))
        if (
            report["algo"] != algo
            or report.get("phase", 0) != policy_phase
            or report.get("direct_share", 0.0) != direct_share
            or [row["seed"] for row in report["episodes"]] != list(DEVELOPMENT_SEEDS)
        ):
            raise ValueError(f"Rapport de développement incompatible : {directory}")
        final_step = report["actual_steps"]
        for step in checkpoint_steps if checkpoint_steps is not None else [final_step]:
            model_path = directory / ("model.zip" if step == final_step else f"step-{step:07d}.zip")
            metrics = report
            if step != final_step:
                model = ALGORITHMS[algo].load(model_path, device="cpu")
                metrics = evaluate(
                    lambda obs, model=model: model.predict(obs, deterministic=True)[0],
                    DEVELOPMENT_SEEDS,
                    direct_share,
                    phase=policy_phase,
                    policy_phase=policy_phase,
                )
            results.append(
                {
                    "model": str(model_path),
                    "seed": report["seed"],
                    "steps": step,
                    "landed": metrics["landed"],
                    "median_distance_m": metrics["median_distance_m"],
                }
            )

    def ranking(result):
        distance = result["median_distance_m"]
        precision = float("inf") if distance is None else distance
        return -result["landed"], precision, result["seed"], result["steps"]

    results.sort(key=ranking)
    return Path(results[0]["model"]), results


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    training = commands.add_parser("train", help="entraîne un réseau résiduel")
    training.add_argument("--algo", choices=ALGORITHMS, required=True)
    training.add_argument("--phase", type=int, choices=(0, 4), default=0)
    training.add_argument("--seed", type=int, required=True)
    training.add_argument("--steps", type=int, default=8192)
    training.add_argument("--out", type=Path, required=True)
    add_wandb_argument(training)
    training.add_argument("--resume", type=Path, help="modèle de départ à affiner")
    training.add_argument("--learning-rate", type=float, help="taux d’apprentissage à appliquer")

    replay = commands.add_parser("evaluate", help="évalue le pilote seul ou une politique résiduelle")
    replay.add_argument("--algo", choices=("pilot", *ALGORITHMS), required=True)
    replay.add_argument("--phase", type=int, choices=range(len(OBSERVATION_SIZES)), default=0)
    replay.add_argument(
        "--policy-phase", type=int, choices=(0, 4), default=0, help="phase d'entraînement du modèle"
    )
    source = replay.add_mutually_exclusive_group()
    source.add_argument("--model", type=Path)
    source.add_argument("--candidates", type=Path, nargs="+")
    replay.add_argument("--checkpoint-steps", type=int, nargs="+", help="pas des checkpoints à départager")
    replay.add_argument("--split", choices=EVALUATION_SPLITS, default="development")
    replay.add_argument("--out", type=Path)
    add_wandb_argument(replay, evaluation=True)
    for command in (training, replay):
        command.add_argument(
            "--direct-share", type=float, default=0.0, help="part de commande directe, de 0 à 1"
        )
    args = parser.parse_args()
    torch.set_num_threads(1)
    if not 0.0 <= args.direct_share <= 1.0:
        parser.error("--direct-share doit être compris entre 0 et 1.")

    if args.command == "train":
        if not 0 <= args.seed < 1000 or args.steps <= 0 or args.steps % 512:
            parser.error("La graine doit être entre 0 et 999 et le budget un multiple positif de 512.")
        if args.learning_rate is not None and (not isfinite(args.learning_rate) or args.learning_rate <= 0):
            parser.error("--learning-rate doit être un nombre fini strictement positif.")
        report = train(args)
    else:
        if (args.algo == "pilot") == bool(args.model or args.candidates):
            parser.error("Indique un modèle ou des candidats pour PPO et SAC, ou utilise le pilote seul.")
        if args.algo == "pilot" and args.direct_share:
            parser.error("Le pilote seul utilise une part de commande directe nulle.")
        if args.policy_phase == 4 and args.algo == "pilot":
            parser.error("--policy-phase 4 requiert un modèle PPO ou SAC.")
        if args.phase == 4 and args.policy_phase == 0 and args.direct_share == 1.0:
            parser.error("La politique de phase 0 ne commande pas le RCS de phase 4.")
        if args.checkpoint_steps is not None and (not args.candidates or min(args.checkpoint_steps) < 0):
            parser.error("--checkpoint-steps nécessite --candidates et des pas positifs ou nuls.")
        model_path = args.model
        ranking = None
        if args.candidates:
            model_path, ranking = select_model(
                args.candidates, args.algo, args.direct_share, args.checkpoint_steps, args.policy_phase
            )
        seeds = EVALUATION_SPLITS[args.split]
        if model_path is not None:
            model = ALGORITHMS[args.algo].load(model_path, device="cpu")
            if model.observation_space.shape != (
                OBSERVATION_SIZES[args.policy_phase],
            ) or model.action_space.shape != (ACTION_SIZES[args.policy_phase],):
                parser.error("Le modèle ne correspond pas à --policy-phase.")
            metrics = evaluate(
                lambda obs: model.predict(obs, deterministic=True)[0],
                seeds,
                args.direct_share,
                phase=args.phase,
                policy_phase=args.policy_phase,
            )
        else:
            metrics = evaluate(lambda obs: np.zeros(3), seeds, phase=args.phase)
        report = {
            "algo": args.algo,
            "split": args.split,
            "phase": args.phase,
            "policy_phase": args.policy_phase if model_path is not None else None,
            "direct_share": args.direct_share,
            "model": str(model_path) if model_path else None,
        }
        report.update(metrics)
        if ranking is not None:
            report["development_ranking"] = ranking
        if args.out:
            save_report(args.out, report)
        track_evaluation(
            f"residual-{args.algo}-p{args.phase}-{args.split}",
            report,
            algorithm=args.algo,
            mode=args.wandb,
            config={key: report[key] for key in ("phase", "policy_phase", "split", "model", "direct_share")},
            out=args.out,
        )
    summary = {key: value for key, value in report.items() if key not in ("episodes", "development_ranking")}
    print(dumps(summary, indent=2))


if __name__ == "__main__":
    main()
