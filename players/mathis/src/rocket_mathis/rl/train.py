"""Entraînement avec Stable-Baselines3, suivi dans WandB et MLflow (rocket_common.tracking).

    uv run python -m rocket_mathis.rl.train --algo ppo --phase 0 --steps 3000000
    uv run python -m rocket_mathis.rl.train --algo sac --phase 0 --steps 500000 --device cuda
    uv run python -m rocket_mathis.rl.train --algo ppo --arch grouped --phase 3 --jump-start

Depuis Python : Training(TrainConfig(algo="ppo", steps=100_000, env=EnvConfig(phase=3))).run().

Curriculum : on part d'un départ facile (difficulté 0) et on monte de 0,1 dès que 80 % de
20 vols déterministes au niveau atteint se posent (jugé tous les 20 000 pas), jusqu'au départ
du contrat (1). Chaque départ tire sa difficulté entre 0 et le niveau atteint : l'agent revoit des
cas faciles et n'oublie pas ce qu'il sait. Avec --jump-start, la difficulté règle plutôt la part
du vol pilotée par le PD (jumpstart.py).

Ablations : `--set gamma=0.995 w_vel=0` change n'importe quel champ de EnvConfig.
À la fin, le meilleur modèle est évalué selon le contrat (graines 10 000 à 10 099).

Sorties dans runs/<nom>/ (ignoré par git) : best_model.zip, final.zip, evaluation.json.
"""

import argparse
import json
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import torch
from stable_baselines3.common.base_class import BaseAlgorithm
from stable_baselines3.common.callbacks import CallbackList
from stable_baselines3.common.logger import HumanOutputFormat, Logger
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.utils import get_schedule_fn
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecEnv

from rocket_common.tracking import TRACKERS, RunInfo, start_trackers
from rocket_mathis.env import EnvConfig, RocketLandingEnv
from rocket_mathis.env.config import add_config_args, config_from_args
from rocket_mathis.evaluation.evaluate import BATCH, evaluate
from rocket_mathis.rl.callbacks import ContractEvalCallback, CurriculumCallback
from rocket_mathis.rl.jumpstart import FLOOR, JumpStart
from rocket_mathis.rl.models import ALGORITHMS, deterministic, freeze_policy, make_model
from rocket_mathis.rl.networks import ARCHITECTURES, transfer_weights

RUNS_DIR = Path.cwd() / "runs"


@dataclass
class TrainConfig:
    """Tout ce qui définit un entraînement (la ligne de commande en est une façon de le remplir)."""

    env: EnvConfig = field(default_factory=EnvConfig)
    overrides: tuple[str, ...] = ()  # les --set appliqués à env, pour l'étiquette « ablation »
    algo: str = "ppo"
    arch: str = "mlp"  # réseau (networks.ARCHITECTURES)
    steps: int = 2_000_000
    seed: int = 0
    n_envs: int | None = None  # par défaut : celui de l'algorithme (8 pour PPO, 1 sinon)
    name: str | None = None
    device: str = "auto"  # auto, cpu ou cuda (le GPU n'aide que SAC et TD3)
    # curriculum
    curriculum: bool = True  # sinon : départs du contrat dès le début
    curriculum_start: float = 0.0  # 1 : départs du contrat (modèle repris d'une phase précédente)
    jump_start: bool = False  # le PD pilote le début des épisodes (jumpstart.py)
    handover_floor: float = FLOOR  # jump start : passation la plus basse (m), au niveau 0
    # reprise d'un modèle et réglages de l'apprentissage
    init: str | None = None  # repartir d'un modèle (.zip), par exemple de la phase précédente
    critic_warmup: int = 0  # pas d'échauffement du critique, politique figée (avec init)
    lr: float | None = None  # taux d'apprentissage (après l'échauffement)
    ent_coef: float = 0.005  # bonus d'entropie de PPO
    log_std: float | None = None  # PPO : log de l'écart-type des actions
    throttle_log_std: float | None = None  # PPO : idem pour la poussée seule
    # suivi
    track: tuple[str, ...] = TRACKERS
    wandb: str = "auto"  # auto, online, offline, disabled

    @property
    def run_name(self) -> str:
        stamp = time.strftime("%m%d-%H%M")
        return self.name or f"mathis-phase{self.env.phase}-{self.algo}-{self.arch}-s{self.seed}-{stamp}"

    @property
    def envs(self) -> int:
        return self.n_envs or ALGORITHMS[self.algo].n_envs


class Training:
    """Un entraînement, étape par étape : suivi, environnements, modèle, callbacks, apprentissage,
    évaluation du contrat, rapport. `run()` enchaîne le tout."""

    def __init__(self, config: TrainConfig):
        self.config = config
        self.name = config.run_name
        self.run_dir = RUNS_DIR / self.name
        self.device = self._device()

    def run(self) -> dict:
        torch.set_num_threads(1)  # petits réseaux : 1 thread est 2× plus rapide que la valeur par défaut
        self.run_dir.mkdir(parents=True, exist_ok=True)
        trackers = self.start_tracking()
        train_env = self.build_envs()
        model = self.build_model(train_env)
        model.set_logger(
            Logger(folder=None, output_formats=[HumanOutputFormat(sys.stdout), *trackers.writers])
        )
        start = time.time()
        callbacks = self.callbacks()
        self.learn(model, callbacks)
        model.save(self.run_dir / "final")
        minutes = (time.time() - start) / 60
        print(f"Entraînement terminé en {minutes:.1f} min")
        self.write_run_info(minutes, curriculum=callbacks.callbacks[0])
        results = self.evaluate(type(model))
        trackers.report(results, minutes=(time.time() - start) / 60, files=[self.run_dir / "evaluation.json"])
        train_env.close()
        return results

    # ------------------------------------------------------------------ étapes

    def start_tracking(self) -> "Trackers":
        c = self.config
        info = RunInfo(
            name=self.name,
            run_dir=self.run_dir,
            params={**asdict(c), "n_envs": c.envs, "env": asdict(c.env)},
            group="mathis",
            tags=[f"phase{c.env.phase}", c.algo, c.arch, *(["ablation"] if c.overrides else [])],
        )
        return Trackers(start_trackers(list(c.track), info, RUNS_DIR, wandb=c.wandb))

    def make_env(self) -> RocketLandingEnv | JumpStart:
        """Environnement d'entraînement : avec jump start, le PD pilote le début des épisodes."""
        env = RocketLandingEnv(self.config.env)
        return JumpStart(env, floor=self.config.handover_floor) if self.config.jump_start else env

    def build_envs(self) -> VecEnv:
        c = self.config
        vec_cls = SubprocVecEnv if c.envs > 1 else DummyVecEnv
        envs = vec_cls([self._monitored for _ in range(c.envs)])
        envs.seed(c.seed)
        return envs

    def build_model(self, env: VecEnv) -> BaseAlgorithm:
        c = self.config
        print(
            f"{self.name} : {c.algo}, réseau {c.arch}, {c.envs} env., {self.device}, "
            f"modifs {list(c.overrides) or 'aucune'}",
            flush=True,
        )
        model = make_model(c.algo, env, c.env.reward.gamma, c.seed, c.arch, c.ent_coef, self.device)
        if c.init:  # transfert : les entrées nouvelles pour ce modèle partent de poids nuls
            widened = transfer_weights(type(model).load(c.init, device=self.device).policy, model.policy)
            print(
                f"poids repris de {c.init} (couches élargies : {', '.join(widened) or 'aucune'})", flush=True
            )
        if c.log_std is not None or c.throttle_log_std is not None:
            # Moins de bruit d'exploration : avec 0,6 d'écart-type, le moteur clignote autour du seuil
            # d'allumage (phase 2). Quentin descend à ~0,07 sur la poussée pour affiner.
            with torch.no_grad():
                if c.log_std is not None:
                    model.policy.log_std[:] = c.log_std
                if c.throttle_log_std is not None:
                    model.policy.log_std[0] = c.throttle_log_std
        return model

    def callbacks(self) -> CallbackList:
        c = self.config
        return CallbackList(
            [
                CurriculumCallback(
                    enabled=c.curriculum,
                    judge_envs=[self.make_env() for _ in range(BATCH)],
                    start=c.curriculum_start,
                ),
                # départs du contrat, graines d'entraînement : jamais celles de l'évaluation finale
                ContractEvalCallback(
                    [RocketLandingEnv(c.env.contract()) for _ in range(BATCH)],
                    self.run_dir,
                    1_000_000 + 100_000 * c.seed,
                ),
            ]
        )

    def learn(self, model: BaseAlgorithm, callbacks: CallbackList) -> None:
        c = self.config
        if c.critic_warmup:
            learning = freeze_policy(model, True)
            print(
                f"échauffement du critique ({c.critic_warmup:,} pas) : {len(learning)} paramètres", flush=True
            )
            model.learn(total_timesteps=c.critic_warmup, callback=callbacks, progress_bar=False)
            freeze_policy(model, False)
        if c.lr is not None:
            model.learning_rate = c.lr
            model.lr_schedule = get_schedule_fn(c.lr)
        model.learn(
            total_timesteps=c.steps - c.critic_warmup,
            callback=callbacks,
            progress_bar=False,
            reset_num_timesteps=not c.critic_warmup,
        )

    def write_run_info(self, minutes: float, curriculum: CurriculumCallback) -> None:
        """run.json : ce que le résumé d'une campagne lit à côté de evaluation.json."""
        info = {"name": self.name, "minutes": minutes, "steps_to_contract": curriculum.contract_step}
        (self.run_dir / "run.json").write_text(json.dumps(info, indent=2), encoding="utf-8")

    def evaluate(self, algo_cls: type[BaseAlgorithm]) -> dict:
        """Évaluation du contrat sur le meilleur modèle (sinon le dernier), sur la vraie tâche."""
        best_path = self.run_dir / "best_model.zip"
        best = algo_cls.load(
            best_path if best_path.exists() else self.run_dir / "final.zip", device=self.device
        )
        results = evaluate(deterministic(best), self.config.env.contract(), batch=True)
        report = json.dumps(results, indent=2, ensure_ascii=False)
        (self.run_dir / "evaluation.json").write_text(report, encoding="utf-8")
        print(report)
        return results

    # ------------------------------------------------------------------ détails

    def _monitored(self) -> Monitor:
        return Monitor(self.make_env())

    def _device(self) -> str:
        if self.config.device != "auto":
            return self.config.device
        # PPO avec un MLP : le CPU est plus rapide (recommandation de SB3)
        return "cuda" if self.config.algo != "ppo" and torch.cuda.is_available() else "cpu"


class Trackers:
    """Les suivis du run (WandB, MLflow) derrière une seule interface."""

    def __init__(self, trackers: list):
        self.trackers = trackers

    @property
    def writers(self) -> list:
        return [t.writer() for t in self.trackers]

    def report(self, results: dict, minutes: float, files: list[Path]) -> None:
        summary = {f"contract/{k}": v for k, v in results.items() if not isinstance(v, dict)}
        summary |= {f"contract/outcome_{k}": v for k, v in results["outcomes"].items()}
        summary["train/minutes"] = minutes
        for tracker in self.trackers:
            tracker.summary(summary)
            for path in files:
                tracker.artifact(path)
            tracker.finish()


def parse_args(argv: list[str] | None = None) -> TrainConfig:
    defaults = TrainConfig()
    parser = argparse.ArgumentParser(description="Entraînement SB3 de la fusée")
    parser.add_argument("--algo", choices=list(ALGORITHMS), default=defaults.algo)
    add_config_args(parser)
    parser.add_argument("--steps", type=int, default=defaults.steps)
    parser.add_argument("--seed", type=int, default=defaults.seed)
    parser.add_argument("--n-envs", type=int, default=None, help="par défaut : 8 pour PPO, 1 sinon")
    parser.add_argument(
        "--arch", choices=list(ARCHITECTURES), default=defaults.arch, help="réseau (networks.py)"
    )
    parser.add_argument("--no-curriculum", action="store_true", help="départs du contrat dès le début")
    parser.add_argument("--curriculum-start", type=float, default=0.0, help="niveau de départ du curriculum")
    parser.add_argument("--jump-start", action="store_true", help="le PD pilote le début des épisodes")
    parser.add_argument(
        "--handover-floor", type=float, default=FLOOR, help="jump start : passation la plus basse (m)"
    )
    parser.add_argument("--init", default=None, help="repartir d'un modèle (.zip)")
    parser.add_argument(
        "--critic-warmup", type=int, default=0, help="pas d'échauffement du critique (avec --init)"
    )
    parser.add_argument("--lr", type=float, default=None, help="taux d'apprentissage (après l'échauffement)")
    parser.add_argument("--ent-coef", type=float, default=defaults.ent_coef, help="bonus d'entropie de PPO")
    parser.add_argument("--log-std", type=float, default=None, help="PPO : log de l'écart-type des actions")
    parser.add_argument("--throttle-log-std", type=float, default=None, help="PPO : idem, poussée seule")
    parser.add_argument("--device", default=defaults.device, help="auto, cpu ou cuda")
    parser.add_argument("--track", choices=TRACKERS, nargs="*", default=list(TRACKERS), help="suivis")
    parser.add_argument("--wandb", choices=["auto", "online", "offline", "disabled"], default=defaults.wandb)
    parser.add_argument("--name", default=None)
    args = parser.parse_args(argv)
    return TrainConfig(
        env=config_from_args(args),
        overrides=tuple(args.set or ()),
        algo=args.algo,
        arch=args.arch,
        steps=args.steps,
        seed=args.seed,
        n_envs=args.n_envs,
        name=args.name,
        device=args.device,
        curriculum=not args.no_curriculum,
        curriculum_start=args.curriculum_start,
        jump_start=args.jump_start,
        handover_floor=args.handover_floor,
        init=args.init,
        critic_warmup=args.critic_warmup,
        lr=args.lr,
        ent_coef=args.ent_coef,
        log_std=args.log_std,
        throttle_log_std=args.throttle_log_std,
        track=tuple(args.track),
        wandb=args.wandb,
    )


def main():
    Training(parse_args()).run()


if __name__ == "__main__":
    main()
