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
from dataclasses import asdict, dataclass, field, fields
from functools import partial
from pathlib import Path

import torch
from stable_baselines3.common.base_class import BaseAlgorithm
from stable_baselines3.common.callbacks import CallbackList
from stable_baselines3.common.logger import HumanOutputFormat, Logger
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.utils import get_schedule_fn
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecEnv, VecNormalize

from rocket_common.tracking import TRACKERS, RunInfo, start_trackers
from rocket_mathis.env import EnvConfig, RocketLandingEnv
from rocket_mathis.env.config import add_config_args, config_from_args
from rocket_mathis.evaluation.evaluate import BATCH, evaluate
from rocket_mathis.rl.callbacks import ContractEvalCallback, CurriculumCallback
from rocket_mathis.rl.jumpstart import FLOOR, JumpStart
from rocket_mathis.rl.models import ALGORITHMS, deterministic, freeze_policy, load_model, make_model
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
    sde: bool = False  # PPO : exploration gSDE (models.SDE), au lieu d'un bruit tiré à chaque pas
    # Récompense mise à l'échelle par l'écart-type du retour (VecNormalize), pendant l'entraînement
    # seulement : les retours vont de −100 à +150 et le critique les apprend bruts sinon.
    normalize_reward: bool = False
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
            Logger(
                folder=None, output_formats=[HumanOutputFormat(sys.stdout), *(t.writer() for t in trackers)]
            )
        )
        start = time.time()
        callbacks = self.callbacks()
        self.learn(model, callbacks)
        model.save(self.run_dir / "final")
        minutes = (time.time() - start) / 60
        print(f"Entraînement terminé en {minutes:.1f} min")
        self.write_run_info(minutes, curriculum=callbacks.callbacks[0])
        results = self.evaluate()
        report(
            trackers, results, minutes=(time.time() - start) / 60, files=[self.run_dir / "evaluation.json"]
        )
        train_env.close()
        return results

    # ------------------------------------------------------------------ étapes

    def start_tracking(self) -> list:
        c = self.config
        info = RunInfo(
            name=self.name,
            run_dir=self.run_dir,
            params={**asdict(c), "n_envs": c.envs, "env": asdict(c.env)},
            group="mathis",
            tags=[f"phase{c.env.phase}", c.algo, c.arch, *(["ablation"] if c.overrides else [])],
        )
        return start_trackers(list(c.track), info, RUNS_DIR, wandb=c.wandb)

    def make_env(self) -> RocketLandingEnv | JumpStart:
        return make_training_env(self.config.env, self.config.jump_start, self.config.handover_floor)

    def build_envs(self) -> VecEnv:
        c = self.config
        vec_cls = SubprocVecEnv if c.envs > 1 else DummyVecEnv
        # chaque sous-processus reçoit seulement la config de l'environnement, pas tout l'entraînement
        factory = partial(make_training_env, c.env, c.jump_start, c.handover_floor, monitor=True)
        envs = vec_cls([factory for _ in range(c.envs)])
        envs.seed(c.seed)
        if c.normalize_reward:
            envs = VecNormalize(envs, norm_obs=False, norm_reward=True, gamma=c.env.reward.gamma)
        return envs

    def build_model(self, env: VecEnv) -> BaseAlgorithm:
        c = self.config
        print(
            f"{self.name} : {c.algo}, réseau {c.arch}, {c.envs} env., {self.device}, "
            f"modifs {list(c.overrides) or 'aucune'}",
            flush=True,
        )
        model = make_model(
            c.algo, env, c.env.reward.gamma, c.seed, c.arch, c.ent_coef, self.device, c.env.observation, c.sde
        )
        if c.init:  # transfert : les entrées nouvelles pour ce modèle partent de poids nuls
            widened = transfer_weights(load_model(c.init, self.device).policy, model.policy)
            print(
                f"poids repris de {c.init} (couches élargies : {', '.join(widened) or 'aucune'})", flush=True
            )
        if c.sde and (c.log_std is not None or c.throttle_log_std is not None):
            raise ValueError("--sde règle son propre bruit : sans --log-std ni --throttle-log-std")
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

    def evaluate(self) -> dict:
        """Évaluation du contrat sur le meilleur modèle (sinon le dernier), sur la vraie tâche."""
        best_path = self.run_dir / "best_model.zip"
        best = load_model(best_path if best_path.exists() else self.run_dir / "final.zip", self.device)
        results = evaluate(deterministic(best), self.config.env.contract(), batch=True)
        report = json.dumps(results, indent=2, ensure_ascii=False)
        (self.run_dir / "evaluation.json").write_text(report, encoding="utf-8")
        print(report)
        return results

    # ------------------------------------------------------------------ détails

    def _device(self) -> str:
        if self.config.device != "auto":
            return self.config.device
        # PPO avec un MLP : le CPU est plus rapide (recommandation de SB3)
        return "cuda" if self.config.algo != "ppo" and torch.cuda.is_available() else "cpu"


def make_training_env(env_config: EnvConfig, jump_start: bool, handover_floor: float, monitor: bool = False):
    """Environnement d'entraînement : avec jump start, le PD pilote le début des épisodes."""
    env = RocketLandingEnv(env_config)
    env = JumpStart(env, floor=handover_floor) if jump_start else env
    return Monitor(env) if monitor else env


def report(trackers: list, results: dict, minutes: float, files: list[Path]) -> None:
    """Résultats du contrat et fichiers du run vers chaque suivi (WandB, MLflow), puis clôture."""
    summary = {f"contract/{k}": v for k, v in results.items() if not isinstance(v, dict)}
    summary |= {f"contract/outcome_{k}": v for k, v in results["outcomes"].items()}
    summary["train/minutes"] = minutes
    for tracker in trackers:
        tracker.summary(summary)
        for path in files:
            tracker.artifact(path)
        tracker.finish()


def parse_args(argv: list[str] | None = None) -> TrainConfig:
    """Ligne de commande → TrainConfig. Les valeurs par défaut sont celles de TrainConfig ; chaque
    option porte le nom d'un champ (sauf --phase et --set, qui donnent env, et --no-curriculum)."""
    d = TrainConfig()
    parser = argparse.ArgumentParser(description="Entraînement SB3 de la fusée")
    add_config_args(parser)
    option = parser.add_argument
    option("--algo", choices=list(ALGORITHMS), default=d.algo)
    option("--arch", choices=list(ARCHITECTURES), default=d.arch, help="réseau (networks.py)")
    option("--steps", type=int, default=d.steps)
    option("--seed", type=int, default=d.seed)
    option("--n-envs", type=int, default=d.n_envs, help="par défaut : celui de l'algorithme (8 pour PPO)")
    option("--name", default=d.name)
    option("--device", default=d.device, help="auto, cpu ou cuda")
    option("--no-curriculum", action="store_true", help="départs du contrat dès le début")
    option(
        "--curriculum-start", type=float, default=d.curriculum_start, help="niveau de départ du curriculum"
    )
    option("--jump-start", action="store_true", help="le PD pilote le début des épisodes")
    option(
        "--handover-floor",
        type=float,
        default=d.handover_floor,
        help="jump start : passation la plus basse (m)",
    )
    option("--init", default=d.init, help="repartir d'un modèle (.zip)")
    option("--critic-warmup", type=int, default=d.critic_warmup, help="pas d'échauffement du critique")
    option("--lr", type=float, default=d.lr, help="taux d'apprentissage (après l'échauffement)")
    option("--ent-coef", type=float, default=d.ent_coef, help="bonus d'entropie de PPO")
    option("--log-std", type=float, default=d.log_std, help="PPO : log de l'écart-type des actions")
    option("--throttle-log-std", type=float, default=d.throttle_log_std, help="PPO : idem, poussée seule")
    option("--normalize-reward", action="store_true", help="récompense mise à l'échelle (VecNormalize)")
    option("--sde", action="store_true", help="PPO : exploration gSDE")
    option("--track", choices=TRACKERS, nargs="*", default=list(d.track), help="suivis")
    option("--wandb", choices=["auto", "online", "offline", "disabled"], default=d.wandb)
    args = parser.parse_args(argv)
    named = {f.name for f in fields(TrainConfig)} - {"env", "overrides", "curriculum", "track"}
    return TrainConfig(
        env=config_from_args(args),
        overrides=tuple(args.set),
        curriculum=not args.no_curriculum,
        track=tuple(args.track),
        **{name: value for name, value in vars(args).items() if name in named},
    )


def main():
    Training(parse_args()).run()


if __name__ == "__main__":
    main()
