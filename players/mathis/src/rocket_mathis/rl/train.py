"""Entraînement avec Stable-Baselines3, suivi dans WandB et MLflow (rocket_common.tracking).

    uv run python -m rocket_mathis.rl.train --algo ppo --phase 0 --steps 3000000
    uv run python -m rocket_mathis.rl.train --algo sac --phase 0 --steps 500000 --device cuda
    uv run python -m rocket_mathis.rl.train --algo td3 --phase 0 --steps 500000
    uv run python -m rocket_mathis.rl.train --algo ppo --arch grouped   # notre réseau (networks.py)

Curriculum : on part d'un départ facile (difficulté 0) et on monte de 0,1 dès que 80 % de
20 vols déterministes au niveau atteint se posent (jugé tous les 20 000 pas), jusqu'au départ
du contrat (1).
Chaque départ tire sa difficulté entre 0 et le niveau atteint : l'agent revoit des cas faciles
et n'oublie pas ce qu'il sait (avec des paliers stricts, PPO s'effondrait à chaque montée).

Ablations : `--set gamma=0.995 w_vel=0` change n'importe quel champ de EnvConfig.
À la fin, le meilleur modèle est évalué selon le contrat (graines 10 000 à 10 099).

Sorties dans runs/<nom>/ (ignoré par git) : best_model.zip, final.zip, evaluation.json.
"""

import argparse
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

import torch
from stable_baselines3.common.callbacks import CallbackList
from stable_baselines3.common.logger import HumanOutputFormat, Logger
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.utils import get_schedule_fn
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

from rocket_common.tracking import TRACKERS, RunInfo, start_trackers
from rocket_mathis.env import RocketLandingEnv
from rocket_mathis.env.config import add_config_args, config_from_args
from rocket_mathis.evaluation.evaluate import BATCH, evaluate
from rocket_mathis.rl.callbacks import ContractEvalCallback, CurriculumCallback
from rocket_mathis.rl.jumpstart import FLOOR, JumpStart
from rocket_mathis.rl.models import deterministic, freeze_policy, make_model
from rocket_mathis.rl.networks import ARCHITECTURES, transfer_weights

RUNS_DIR = Path.cwd() / "runs"


def main():
    parser = argparse.ArgumentParser(description="Entraînement SB3 de la fusée")
    parser.add_argument("--algo", choices=["ppo", "sac", "td3"], default="ppo")
    add_config_args(parser)
    parser.add_argument("--steps", type=int, default=2_000_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--n-envs", type=int, default=None, help="par défaut : 8 pour PPO, 1 sinon")
    parser.add_argument("--arch", choices=list(ARCHITECTURES), default="mlp", help="réseau (networks.py)")
    parser.add_argument("--no-curriculum", action="store_true", help="départs du contrat dès le début")
    parser.add_argument("--ent-coef", type=float, default=0.005, help="bonus d'entropie de PPO")
    parser.add_argument("--device", default="auto", help="auto, cpu ou cuda (le GPU n'aide que SAC et TD3)")
    parser.add_argument("--track", choices=TRACKERS, nargs="*", default=list(TRACKERS), help="suivis")
    parser.add_argument("--wandb", choices=["auto", "online", "offline", "disabled"], default="auto")
    parser.add_argument("--name", default=None)
    parser.add_argument(
        "--init", default=None, help="repartir d'un modèle (.zip), par exemple celui de la phase précédente"
    )
    parser.add_argument(
        "--jump-start",
        action="store_true",
        help="le PD pilote le début des épisodes, sa part diminue avec le curriculum (jumpstart.py)",
    )
    parser.add_argument(
        "--handover-floor",
        type=float,
        default=FLOOR,
        help="jump start : passation la plus basse (m), au niveau 0",
    )
    parser.add_argument(
        "--critic-warmup",
        type=int,
        default=0,
        help="pas d'échauffement du critique, politique figée (avec --init)",
    )
    parser.add_argument("--lr", type=float, default=None, help="taux d'apprentissage (après l'échauffement)")
    parser.add_argument("--log-std", type=float, default=None, help="PPO : log de l'écart-type des actions")
    parser.add_argument(
        "--throttle-log-std",
        type=float,
        default=None,
        help="PPO : idem pour la poussée seule (moins de clignotement)",
    )
    parser.add_argument(
        "--curriculum-start",
        type=float,
        default=0.0,
        help="niveau de départ du curriculum (1 : départs du contrat)",
    )
    args = parser.parse_args()

    torch.set_num_threads(1)  # petits réseaux : 1 thread est 2× plus rapide que la valeur par défaut
    config = config_from_args(args)
    n_envs = args.n_envs or (8 if args.algo == "ppo" else 1)
    name = (
        args.name
        or f"mathis-phase{config.phase}-{args.algo}-{args.arch}-s{args.seed}-{time.strftime('%m%d-%H%M')}"
    )
    run_dir = RUNS_DIR / name
    run_dir.mkdir(parents=True, exist_ok=True)

    info = RunInfo(
        name=name,
        run_dir=run_dir,
        params={**vars(args), "n_envs": n_envs, "env": asdict(config)},
        group="mathis",
        tags=[f"phase{config.phase}", args.algo, args.arch, *(["ablation"] if args.set else [])],
    )
    trackers = start_trackers(args.track, info, RUNS_DIR, wandb=args.wandb)

    def training_env():
        """Environnement d'entraînement : avec --jump-start, le PD pilote le début des épisodes."""
        env = RocketLandingEnv(config)
        return JumpStart(env, floor=args.handover_floor) if args.jump_start else env

    def make_env(rank: int):
        def _init():
            return Monitor(training_env())

        return _init

    vec_cls = SubprocVecEnv if n_envs > 1 else DummyVecEnv
    train_env = vec_cls([make_env(i) for i in range(n_envs)])
    train_env.seed(args.seed)
    device = args.device
    if device == "auto":  # PPO avec un MLP : le CPU est plus rapide (recommandation de SB3)
        device = "cuda" if args.algo != "ppo" and torch.cuda.is_available() else "cpu"
    print(
        f"{name} : {args.algo}, réseau {args.arch}, {n_envs} env., {device}, modifs {args.set or 'aucune'}",
        flush=True,
    )
    model = make_model(args.algo, train_env, config.gamma, args.seed, args.arch, args.ent_coef, device)
    if args.init:  # transfert : les entrées nouvelles pour ce modèle partent de poids nuls
        widened = transfer_weights(model.__class__.load(args.init, device=device).policy, model.policy)
        print(
            f"poids repris de {args.init} (couches élargies : {', '.join(widened) or 'aucune'})", flush=True
        )
    if args.log_std is not None or args.throttle_log_std is not None:
        # Moins de bruit d'exploration : avec 0,6 d'écart-type, le moteur clignote autour du seuil
        # d'allumage (phase 2). Quentin descend à ~0,07 sur la poussée pour affiner.
        with torch.no_grad():
            if args.log_std is not None:
                model.policy.log_std[:] = args.log_std
            if args.throttle_log_std is not None:
                model.policy.log_std[0] = args.throttle_log_std
    writers = [HumanOutputFormat(sys.stdout), *(t.writer() for t in trackers)]
    model.set_logger(Logger(folder=None, output_formats=writers))
    callbacks = CallbackList(
        [
            CurriculumCallback(
                enabled=not args.no_curriculum,
                judge_envs=[training_env() for _ in range(BATCH)],
                start=args.curriculum_start,
            ),
            # départs du contrat, graines d'entraînement : jamais celles de l'évaluation finale
            ContractEvalCallback(
                [RocketLandingEnv(config.contract()) for _ in range(BATCH)],
                run_dir,
                1_000_000 + 100_000 * args.seed,
            ),
        ]
    )

    start = time.time()
    if args.critic_warmup:
        learning = freeze_policy(model, True)
        print(
            f"échauffement du critique ({args.critic_warmup:,} pas) : {len(learning)} paramètres", flush=True
        )
        model.learn(total_timesteps=args.critic_warmup, callback=callbacks, progress_bar=False)
        freeze_policy(model, False)
    if args.lr is not None:
        model.learning_rate = args.lr
        model.lr_schedule = get_schedule_fn(args.lr)
    model.learn(
        total_timesteps=args.steps - args.critic_warmup,
        callback=callbacks,
        progress_bar=False,
        reset_num_timesteps=not args.critic_warmup,
    )
    model.save(run_dir / "final")
    print(f"Entraînement terminé en {(time.time() - start) / 60:.1f} min")

    # Évaluation du contrat sur le meilleur modèle (sinon le dernier), sur la vraie tâche
    best_path = run_dir / "best_model.zip"
    best = model.__class__.load(best_path if best_path.exists() else run_dir / "final.zip", device=device)
    results = evaluate(deterministic(best), config.contract(), batch=True)
    report = json.dumps(results, indent=2, ensure_ascii=False)
    (run_dir / "evaluation.json").write_text(report, encoding="utf-8")
    print(json.dumps(results, indent=2, ensure_ascii=False))
    summary = {f"contract/{k}": v for k, v in results.items() if not isinstance(v, dict)}
    summary |= {f"contract/outcome_{k}": v for k, v in results["outcomes"].items()}
    summary["train/minutes"] = (time.time() - start) / 60
    for tracker in trackers:
        tracker.summary(summary)
        tracker.artifact(run_dir / "evaluation.json")
        tracker.finish()
    train_env.close()


if __name__ == "__main__":
    main()
