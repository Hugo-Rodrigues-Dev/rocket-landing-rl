"""Entraînement à difficulté fixe ou par paliers dans le simulateur."""

from argparse import ArgumentParser
from json import dumps, loads
from math import isfinite
from pathlib import Path
from tempfile import mkdtemp

import torch
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize

from rocket_quentin.common.env import CURRICULUM_POWER, EASY_START, OBSERVATION_SIZES, RocketLandingEnv
from rocket_quentin.common.evaluation import (
    COMPARISON_SEEDS,
    CONTRACT_SEEDS,
    DEVELOPMENT_SEEDS,
    evaluate_policy,
    normalized_policy,
)
from rocket_quentin.common.reward import DecisionCost, ProgressReward, approach_potential
from rocket_quentin.common.training_stats import TrainingStatsCallback
from rocket_quentin.tracking import TRAINING_TAG, add_wandb_argument, configure_wandb, log_training_checkpoint

STANDARD_LEVELS = tuple(level / 10 for level in range(11))
CURRICULA = {
    "standard": STANDARD_LEVELS,
    "intermediate": (*STANDARD_LEVELS[:2], 0.15, *STANDARD_LEVELS[2:]),
    "flight": (0.0, 0.15, 0.25, 0.35, 0.5, 0.65, 0.8, 1.0),
    "fine": tuple(level / 20 for level in range(21)),
}
PROMOTION_SUCCESS_RATE = 0.8


class CurriculumCallback(BaseCallback):
    def __init__(
        self,
        eval_every: int,
        total_steps: int,
        levels: tuple[float, ...],
        run,
        run_dir: Path,
        *,
        first_eval_step: int,
        phase: int = 0,
        altitude_only=False,
        previous_level_share=0.0,
        initial_level=0,
    ):
        super().__init__()
        self.eval_every = eval_every
        self.total_steps = total_steps
        self.levels = levels
        self.first_eval_step = first_eval_step
        self.phase = phase
        self.altitude_only = altitude_only
        self.previous_level_share = previous_level_share
        self.run = run
        self.run_dir = run_dir
        self.level = initial_level
        self.history = []

    def _on_step(self) -> bool:
        steps = self.num_timesteps
        if self.first_eval_step <= steps < self.total_steps and steps % self.eval_every == 0:
            self._assess(allow_promotion=True)
        return True

    def _on_training_end(self) -> None:
        # SB3 appelle _on_step avant la mise à jour du réseau du pas courant.
        self._assess(allow_promotion=False)

    def _assess(self, *, allow_promotion: bool) -> None:
        difficulty = self.levels[self.level]
        report = evaluate_policy(
            normalized_policy(self.model, self.training_env),
            DEVELOPMENT_SEEDS,
            difficulty,
            altitude_only=self.altitude_only,
            phase=self.phase,
        )
        entry = {"steps": self.num_timesteps, "difficulty": difficulty, **report}
        success_rate = report["success_rate"]
        if allow_promotion and self.level < len(self.levels) - 1 and success_rate >= PROMOTION_SUCCESS_RATE:
            self.level += 1
            self.training_env.env_method(
                "set_start_difficulty",
                self.levels[self.level],
                previous_level_share=self.previous_level_share,
            )
        entry["next_difficulty"] = self.levels[self.level]
        self.history.append(entry)
        (self.run_dir / "curriculum.json").write_text(dumps(self.history, indent=2), encoding="utf-8")
        self.run.log({f"curriculum/{key}": value for key, value in entry.items()}, step=self.num_timesteps)
        print(
            f"{self.num_timesteps} pas | difficulté {difficulty:.2f} | réussite {success_rate:.0%} "
            f"| prochain départ {entry['next_difficulty']:.2f}",
            flush=True,
        )


class FixedLevelCallback(BaseCallback):
    """Sauvegarde et mesure les modèles sur des départs non utilisés pour les promotions."""

    def __init__(self, interval: int, curriculum: CurriculumCallback, probe_levels: list[float]):
        super().__init__()
        self.interval = interval
        self.curriculum = curriculum
        self.probe_levels = probe_levels
        self.history = []

    def _on_step(self) -> bool:
        steps = self.num_timesteps
        if steps < self.curriculum.total_steps and steps % self.interval == 0:
            folder = self.curriculum.run_dir / "checkpoints" / f"step-{steps:05d}"
            folder.mkdir(parents=True, exist_ok=True)
            self.model.save(folder / "model.zip")
            self.training_env.save(folder / "vec_normalize.pkl")
            self._assess()
        return True

    def _on_training_end(self) -> None:
        self._assess()

    def _assess(self) -> None:
        policy = normalized_policy(self.model, self.training_env)
        index = self.curriculum.level
        current = self.curriculum.levels[index]
        previous = self.curriculum.levels[index - 1] if index else None
        levels = {*self.probe_levels, current}
        if previous is not None:
            levels.add(previous)
        scores = {
            str(level): evaluate_policy(
                policy,
                COMPARISON_SEEDS,
                level,
                altitude_only=self.curriculum.altitude_only,
                phase=self.curriculum.phase,
            )
            for level in sorted(levels)
        }
        self.history.append(
            {
                "steps": self.num_timesteps,
                "current_level": current,
                "previous_level": previous,
                "levels": scores,
            }
        )
        report_file = self.curriculum.run_dir / "fixed-levels.json"
        report_file.write_text(dumps(self.history, indent=2), encoding="utf-8")
        summary = " | ".join(
            f"niveau {level} : {report['success_rate']:.0%}" for level, report in scores.items()
        )
        print(f"{self.num_timesteps} pas | comparaison fixe | {summary}", flush=True)


def train(algorithm, settings: dict) -> None:
    import wandb

    name = algorithm.__name__.lower()
    parser = ArgumentParser(description=f"Entraîne {name.upper()} à difficulté fixe ou par paliers.")
    parser.add_argument("--phase", type=int, choices=range(len(OBSERVATION_SIZES)), default=0)
    parser.add_argument("--steps", type=int, default=50_000)
    parser.add_argument("--eval-every", type=int, default=2_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--reward", choices=("sparse", "progress", "approach"), default="sparse")
    parser.add_argument("--step-cost", type=float, default=0.0, help="coût soustrait à chaque décision")
    parser.add_argument("--curriculum", choices=tuple(CURRICULA), default="standard")
    parser.add_argument("--max-difficulty", type=float, default=1.0, help="dernier palier d'entraînement")
    parser.add_argument("--fixed-difficulty", type=float, help="difficulté de départ constante, de 0 à 1")
    parser.add_argument("--altitude-only", action="store_true")
    parser.add_argument("--previous-level-share", type=float, default=0.0)
    parser.add_argument(
        "--probe-every", type=int, default=0, help="intervalle de mesure fixe, 0 pour désactiver"
    )
    parser.add_argument("--probe-levels", type=float, nargs="+", default=[0.2, 0.3])
    add_wandb_argument(parser)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--num-envs", type=int, default=1, help="simulateurs parallèles pour PPO")
    parser.add_argument("--resume", type=Path, help="dossier d’un run PPO à poursuivre avec --steps de plus")
    parser.add_argument("--run-root", default=f"players/quentin/runs/{name}")
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA est indisponible dans cet environnement PyTorch.")
    if args.steps <= 0 or args.eval_every <= 0:
        parser.error("--steps et --eval-every doivent être positifs.")
    if not isfinite(args.step_cost) or args.step_cost < 0:
        parser.error("--step-cost doit être un nombre fini positif ou nul.")
    rollout_steps = settings.get("n_steps", 1)
    if args.steps % rollout_steps:
        parser.error(f"--steps doit être un multiple de {rollout_steps} avec {name.upper()}.")
    if args.probe_every < 0:
        parser.error("--probe-every doit être positif ou nul.")
    if args.num_envs < 1 or (name != "ppo" and args.num_envs != 1):
        parser.error("--num-envs est réservé à PPO et doit être positif.")
    if any(interval % args.num_envs for interval in (rollout_steps, args.eval_every, args.probe_every)):
        parser.error("--num-envs doit diviser la taille d’une collecte et les intervalles d’évaluation.")
    settings = {**settings}
    if name == "ppo":
        settings["n_steps"] = rollout_steps // args.num_envs
    if any(not 0.0 <= level <= 1.0 for level in args.probe_levels):
        parser.error("--probe-levels doit contenir des difficultés entre 0 et 1.")
    if args.fixed_difficulty is None:
        levels = CURRICULA[args.curriculum]
        if args.max_difficulty not in levels:
            parser.error("--max-difficulty doit correspondre à un palier du curriculum choisi.")
        levels = levels[: levels.index(args.max_difficulty) + 1]
    else:
        if not 0.0 <= args.fixed_difficulty <= 1.0:
            parser.error("--fixed-difficulty doit être compris entre 0 et 1.")
        if args.curriculum != "standard" or args.max_difficulty != 1.0 or args.previous_level_share:
            parser.error("--fixed-difficulty utilise un seul palier, sans plafond ni mélange de départs.")
        levels = (args.fixed_difficulty,)
    if not 0.0 <= args.previous_level_share < 1.0:
        parser.error("--previous-level-share doit être compris entre 0 et 1 exclu.")
    reserved_seeds = (CONTRACT_SEEDS, DEVELOPMENT_SEEDS, COMPARISON_SEEDS)
    if args.seed < 0 or any(args.seed in seeds for seeds in reserved_seeds):
        parser.error("Choisis une graine positive ou nulle en dehors des plages réservées à l'évaluation.")

    initial_level = previous_steps = 0
    if args.resume:
        if name != "ppo":
            parser.error("--resume est réservé à PPO.")
        try:
            previous = loads((args.resume / "config.json").read_text(encoding="utf-8"))
            history = loads((args.resume / "curriculum.json").read_text(encoding="utf-8"))
            initial_level = levels.index(history[-1]["next_difficulty"])
            previous_steps = previous.get("previous_steps", 0) + history[-1]["steps"]
        except (OSError, ValueError, IndexError, KeyError) as error:
            parser.error(f"Dossier de reprise invalide : {error}")
        if previous.get("algorithm") != name or tuple(previous.get("curriculum_levels", ())) != levels:
            parser.error("Le run de reprise doit utiliser PPO et les mêmes paliers.")
        for key in ("phase", "seed", "reward", "step_cost", "altitude_only", "previous_level_share"):
            if previous.get(key) != getattr(args, key):
                parser.error(f"Le run de reprise utilise une autre valeur pour {key}.")
        for name_in_run in ("model.zip", "vec_normalize.pkl"):
            if not (args.resume / name_in_run).is_file():
                parser.error(f"Fichier de reprise manquant : {name_in_run}.")

    runs_dir = Path(args.run_root)
    runs_dir.mkdir(parents=True, exist_ok=True)
    variant = f"{args.curriculum}-altitude" if args.altitude_only else args.curriculum
    if args.previous_level_share:
        variant += "-mixed"
    if args.max_difficulty < 1.0:
        cap_label = str(args.max_difficulty).replace(".", "p")
        variant += f"-cap{cap_label}"
    if args.fixed_difficulty is not None:
        level_label = str(args.fixed_difficulty).replace(".", "p")
        variant = f"fixed{level_label}{'-altitude' if args.altitude_only else ''}"
    if args.step_cost:
        cost_label = str(args.step_cost).replace(".", "p")
        variant += f"-c{cost_label}"
    run_dir = Path(mkdtemp(prefix=f"p{args.phase}-{args.reward}-{variant}-s{args.seed}-", dir=runs_dir))
    print(f"Résultats : {run_dir}", flush=True)
    config = {
        **vars(args),
        "resume": str(args.resume) if args.resume else None,
        "previous_steps": previous_steps,
        "algorithm": name,
        **settings,
        "easy_start": EASY_START,
        "curriculum_power": CURRICULUM_POWER,
        "curriculum_levels": levels,
        "promotion_success_rate": PROMOTION_SUCCESS_RATE if len(levels) > 1 else None,
        "development_seeds": list(DEVELOPMENT_SEEDS),
        "comparison_seeds": list(COMPARISON_SEEDS) if args.probe_every else [],
    }
    (run_dir / "config.json").write_text(dumps(config, indent=2), encoding="utf-8")

    def make_training_env():
        base_env = RocketLandingEnv(
            start_difficulty=levels[initial_level], altitude_only=args.altitude_only, phase=args.phase
        )
        if args.previous_level_share and initial_level:
            base_env.set_start_difficulty(levels[initial_level - 1])
            base_env.set_start_difficulty(
                levels[initial_level], previous_level_share=args.previous_level_share
            )
        if args.reward == "approach":
            base_env = ProgressReward(base_env, approach_potential)
        elif args.reward == "progress":
            base_env = ProgressReward(base_env)
        if args.step_cost:
            base_env = DecisionCost(base_env, args.step_cost)
        return base_env

    torch.set_num_threads(1)
    factories = [make_training_env] * args.num_envs
    vector_env = (
        DummyVecEnv(factories) if args.num_envs == 1 else SubprocVecEnv(factories, start_method="spawn")
    )
    try:
        env = (
            VecNormalize.load(args.resume / "vec_normalize.pkl", vector_env)
            if args.resume
            else VecNormalize(vector_env, norm_reward=False)
        )
        with wandb.init(
            project="rocket-landing-rl",
            group="quentin",
            job_type="training",
            tags=[TRAINING_TAG, f"phase{args.phase}", name, args.reward, variant],
            name=run_dir.name,
            mode=configure_wandb(args.wandb),
            dir=str(run_dir),
            config=config,
        ) as run:
            if args.resume:
                model = algorithm.load(
                    args.resume / "model.zip", env=env, seed=args.seed, device=args.device, **settings
                )
            else:
                model = algorithm("MlpPolicy", env, seed=args.seed, device=args.device, **settings)
            curriculum = CurriculumCallback(
                args.eval_every,
                args.steps,
                levels,
                run,
                run_dir,
                first_eval_step=settings.get("learning_starts", rollout_steps + 1),
                phase=args.phase,
                altitude_only=args.altitude_only,
                previous_level_share=args.previous_level_share,
                initial_level=initial_level,
            )
            callbacks = [TrainingStatsCallback(args.eval_every, args.steps, run_dir)]
            if args.probe_every:
                # Mesure le modèle au palier en cours avant une éventuelle promotion au même pas.
                callbacks.append(FixedLevelCallback(args.probe_every, curriculum, args.probe_levels))
            callbacks.append(curriculum)
            model.learn(total_timesteps=args.steps, callback=callbacks)
            model.save(run_dir / "model.zip")
            env.save(run_dir / "vec_normalize.pkl")
            log_training_checkpoint(run, run_dir / "model.zip", run_dir / "vec_normalize.pkl")
    finally:
        vector_env.close()
