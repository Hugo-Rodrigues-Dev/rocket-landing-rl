"""Entraîne et compare PPO grouped avec le protocole de Mathis, phases 0 et 1."""

import argparse
import json
import sys
from functools import partial
from pathlib import Path

import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.logger import HumanOutputFormat, Logger
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

from rocket_common.tracking import RunInfo, start_trackers
from rocket_mathis.env import EnvConfig, RocketLandingEnv
from rocket_mathis.rl.callbacks import CurriculumCallback
from rocket_mathis.rl.models import make_model
from rocket_quentin.ppo.grouped_env import GroupedEnv
from rocket_quentin.ppo.grouped_evaluation import evaluate
from rocket_quentin.tracking import (
    TRAINING_TAG,
    add_wandb_argument,
    configure_wandb,
    log_training_checkpoint,
    track_evaluation,
)

SCENES = {
    "quentin": GroupedEnv,
    "mathis": RocketLandingEnv,
    "quentin-v2-suspended": partial(GroupedEnv, suspension=True),
}
CHECKPOINT_INTERVAL = 25_000


def score(model, scene):
    return {
        f"phase{phase}": evaluate(
            lambda obs: model.predict(obs, deterministic=True)[0],
            EnvConfig(phase=phase, observation="v1"),
            env_factory=scene,
        )
        for phase in (0, 1)
    }


def train(args):
    args.out.mkdir(parents=True)
    config = EnvConfig(phase=0, observation="v1")
    scene = SCENES[args.scene]
    protocol = "contract-v2" if args.scene == "quentin-v2-suspended" else "pre-contract-v2"
    info = RunInfo(
        name=args.out.name,
        run_dir=args.out.resolve(),
        params={
            "phase": 0,
            "steps": args.steps,
            "seed": args.seed,
            "n_envs": args.envs,
            "scene": args.scene,
            "simulator_protocol": protocol,
        },
        group="quentin",
        tags=[TRAINING_TAG, "phase0", "ppo", "grouped", args.scene],
    )
    trackers = start_trackers(["wandb"], info, args.out.parent, wandb=configure_wandb(args.wandb))
    train_env = None
    eval_env = None

    def make_env():
        return Monitor(scene(config))

    try:
        vectorizer = SubprocVecEnv if args.envs > 1 else DummyVecEnv
        train_env = vectorizer([make_env] * args.envs)
        train_env.seed(args.seed)
        eval_env = DummyVecEnv([make_env])
        eval_env.seed(args.seed + 1000)

        model = make_model(
            "ppo",
            train_env,
            config.reward.gamma,
            args.seed,
            "grouped",
            0.005,
            "cpu",
            observation=config.observation,
        )
        model.set_logger(
            Logger(
                folder=None,
                output_formats=[HumanOutputFormat(sys.stdout), *(tracker.writer() for tracker in trackers)],
            )
        )
        checkpoint = EvalCallback(
            eval_env,
            n_eval_episodes=20,
            eval_freq=max(CHECKPOINT_INTERVAL // args.envs, 1),
            best_model_save_path=str(args.out),
            deterministic=True,
            verbose=0,
        )
        model.learn(args.steps, callback=[CurriculumCallback(), checkpoint])
        final_path = args.out / "final.zip"
        model.save(final_path)
        best_path = args.out / "best_model.zip"
        selected = best_path if best_path.exists() else final_path
        best = PPO.load(selected, device="cpu")
        result = {
            "scene": args.scene,
            "seed": args.seed,
            "trained_steps": model.num_timesteps,
            "evaluated_steps": best.num_timesteps,
            "checkpoint": selected.name,
            **score(best, scene),
        }
        write_result(result, args.out / "evaluation.json")
        metrics = {
            f"contract/{phase}/{key}": value
            for phase in ("phase0", "phase1")
            for key, value in result[phase].items()
            if key != "outcomes"
        }
        for tracker in trackers:
            tracker.summary(metrics)
            checkpoints = (selected, final_path) if selected != final_path else (final_path,)
            log_training_checkpoint(tracker.run, *checkpoints)
            tracker.artifact(args.out / "evaluation.json")
    finally:
        if train_env is not None:
            train_env.close()
        if eval_env is not None:
            eval_env.close()
        for tracker in trackers:
            tracker.finish()


def write_result(result, path):
    content = json.dumps(result, indent=2, ensure_ascii=False)
    if path is not None:
        path.write_text(content + "\n", encoding="utf-8")
    print(content, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    training = commands.add_parser("train")
    training.add_argument("--out", type=Path, required=True)
    training.add_argument("--scene", choices=SCENES, default="quentin")
    training.add_argument("--seed", type=int, default=0)
    training.add_argument("--steps", type=int, default=1_500_000)
    training.add_argument("--envs", type=int, default=4)
    add_wandb_argument(training)
    testing = commands.add_parser("evaluate")
    testing.add_argument("model", type=Path)
    testing.add_argument("--scene", choices=SCENES, default="quentin")
    testing.add_argument("--out", type=Path)
    add_wandb_argument(testing, evaluation=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.command == "train":
        if args.envs < 1 or args.steps < 1:
            parser.error("Le nombre d’environnements et de décisions doit être positif.")
        if not 0 <= args.seed or args.seed + args.envs > 1000:
            parser.error("Les graines de collecte doivent rester entre 0 et 999.")
        train(args)
    else:
        model = PPO.load(args.model, device="cpu")
        result = {
            "scene": args.scene,
            "seed": model.seed,
            "evaluated_steps": model.num_timesteps,
            **score(model, SCENES[args.scene]),
        }
        write_result(result, args.out)
        track_evaluation(
            f"{args.model.stem}-grouped-evaluation",
            result,
            algorithm="ppo",
            mode=args.wandb,
            config={"model": str(args.model), "scene": args.scene, "phases": [0, 1]},
            out=args.out,
        )


if __name__ == "__main__":
    main()
