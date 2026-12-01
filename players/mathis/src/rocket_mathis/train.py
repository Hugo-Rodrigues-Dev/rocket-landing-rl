"""Entraînement avec Stable-Baselines3, suivi dans WandB et MLflow (rocket_common.tracking).

    uv run python -m rocket_mathis.train --algo ppo --phase 0 --steps 3000000
    uv run python -m rocket_mathis.train --algo sac --phase 0 --steps 500000 --device cuda
    uv run python -m rocket_mathis.train --algo td3 --phase 0 --steps 500000
    uv run python -m rocket_mathis.train --algo ppo --arch grouped   # notre réseau (networks.py)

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
from collections import Counter, deque
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO, SAC, TD3
from stable_baselines3.common.callbacks import BaseCallback, CallbackList
from stable_baselines3.common.logger import HumanOutputFormat, Logger
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.noise import NormalActionNoise
from stable_baselines3.common.utils import get_schedule_fn
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

from rocket_common.tracking import TRACKERS, RunInfo, start_trackers
from rocket_mathis.config import add_config_args, config_from_args
from rocket_mathis.env import RocketLandingEnv
from rocket_mathis.evaluate import BATCH, evaluate, play
from rocket_mathis.jumpstart import FLOOR, JumpStart
from rocket_mathis.networks import ARCHITECTURES, policy_kwargs, transfer_weights

RUNS_DIR = Path.cwd() / "runs"
OUTCOMES = ("landed", "hard_landing", "crash", "water", "out_of_bounds", "timeout")


# ---------------------------------------------------------------------------- curriculum


class CurriculumCallback(BaseCallback):
    """Monte la difficulté du départ quand l'agent réussit, et journalise les issues des épisodes.

    Deux façons de juger s'il faut monter :
    - `judge_envs` donnés : tous les `judge_every` pas, `judge_episodes` vols **déterministes**
      (l'action moyenne, comme à l'évaluation du contrat) au niveau atteint. En phase 2, le bruit
      d'exploration fait clignoter le moteur (allumé / éteint) : jugé sur les épisodes
      d'entraînement, l'agent restait bloqué à un niveau qu'il réussissait sans bruit.
    - sinon : les 100 derniers épisodes d'entraînement de la tranche haute [d − increment, d]
      (les départs faciles du mélange gonfleraient le taux de réussite).
    """

    def __init__(
        self,
        enabled: bool = True,
        threshold=0.8,
        increment=0.1,
        window=100,
        judge_envs: list[RocketLandingEnv] | None = None,
        judge_episodes=20,
        judge_every=20_000,
        start=0.0,
    ):
        super().__init__()
        self.enabled = enabled
        self.threshold, self.increment = threshold, increment
        self.recent = deque(maxlen=window)  # toutes les issues, pour le suivi
        self.top = deque(maxlen=window)  # tranche haute, pour monter de niveau
        # start : niveau de départ. 1 pour un modèle repris d'une phase précédente, qui sait déjà
        # voler depuis les départs du contrat : repartir de 0 le lui faisait oublier (transfert
        # phase 2 → 3 : de 71 % à 5-25 %).
        self.difficulty = start if self.enabled else 1.0
        self.judge_envs, self.judge_episodes, self.judge_every = judge_envs, judge_episodes, judge_every
        self._next_judge = judge_every
        self._judge_seed = 2_000_000  # loin des graines d'entraînement et de celles du contrat

    def _set(self):
        self.training_env.env_method("set_difficulty", self.difficulty, mixed_band=self.increment)

    def _on_training_start(self):
        if self.enabled:  # sinon : départs du contrat, config inchangé
            self._set()

    def _judge(self) -> float:
        """Taux de réussite de vols déterministes au niveau atteint (haut de la tranche), joués en lot."""
        for env in self.judge_envs:
            env.set_difficulty(self.difficulty)
        seeds = range(self._judge_seed, self._judge_seed + self.judge_episodes)
        self._judge_seed += self.judge_episodes
        episodes = play(deterministic(self.model), self.judge_envs, seeds)
        return sum(info["outcome"] == "landed" for _, info in episodes) / self.judge_episodes

    def _ready(self) -> bool:
        if self.judge_envs is None:
            full = len(self.top) == self.top.maxlen
            return full and sum(self.top) / len(self.top) >= self.threshold
        if self.num_timesteps < self._next_judge:
            return False
        self._next_judge = self.num_timesteps + self.judge_every
        success = self._judge()
        self.logger.record("curriculum/judge_success", success)
        return success >= self.threshold

    def _on_step(self) -> bool:
        for done, info in zip(self.locals["dones"], self.locals["infos"], strict=True):
            if done:
                self.recent.append(info["outcome"])
                if info["start_difficulty"] >= self.difficulty - self.increment - 1e-9:
                    self.top.append(info["outcome"] == "landed")
        if not self.recent:
            return True
        counts = Counter(self.recent)
        for outcome in OUTCOMES:
            self.logger.record(f"outcomes/{outcome}", counts[outcome] / len(self.recent))
        self.logger.record("curriculum/difficulty", self.difficulty)
        if self.top:
            self.logger.record("curriculum/top_band_success", sum(self.top) / len(self.top))
        if self.enabled and self.difficulty < 1.0 and self._ready():
            self.difficulty = round(min(1.0, self.difficulty + self.increment), 2)
            self._set()
            self.top.clear()
            print(f"[curriculum] difficulté → {self.difficulty} (pas {self.num_timesteps:,})", flush=True)
        return True


# ---------------------------------------------------------------------------- modèles


def deterministic(model):
    """Politique en lot du modèle SB3 : l'action moyenne, sans tirage."""
    return lambda observations: model.predict(observations, deterministic=True)[0]


class ContractEvalCallback(BaseCallback):
    """Tous les `eval_every` pas : `episodes` vols déterministes depuis les départs du contrat,
    joués en lot, et sauvegarde du meilleur modèle.

    Meilleur = le plus de poses, puis le meilleur retour moyen. Choisi au seul retour moyen (comme
    l'EvalCallback de SB3), le transfert critique-échauffé gardait la politique de départ pour les
    4 graines. Les graines de sélection sont toujours les mêmes, pour comparer les modèles sur les
    mêmes vols ; elles sont propres à cette sélection (jamais celles du contrat, 10 000 à 10 099).
    Journal : eval/mean_reward, eval/mean_ep_length, eval/success_rate.
    """

    def __init__(
        self, envs: list[RocketLandingEnv], save_dir: Path, first_seed: int, episodes=40, eval_every=25_000
    ):
        super().__init__()
        self.envs, self.save_dir, self.episodes, self.eval_every = envs, save_dir, episodes, eval_every
        self.seeds = range(first_seed, first_seed + episodes)
        self._next = eval_every
        self.best = (-1.0, -np.inf)

    def _on_step(self) -> bool:
        if self.num_timesteps < self._next:
            return True
        self._next += self.eval_every
        episodes = play(deterministic(self.model), self.envs, self.seeds)
        mean = float(np.mean([total for total, _ in episodes]))
        success = float(np.mean([info["is_success"] for _, info in episodes]))
        self.logger.record("eval/mean_reward", mean)
        self.logger.record("eval/mean_ep_length", float(np.mean([info["length"] for _, info in episodes])))
        self.logger.record("eval/success_rate", success)
        self.logger.record("time/total_timesteps", self.num_timesteps, exclude="tensorboard")
        self.logger.dump(self.num_timesteps)
        if (success, mean) > self.best:
            self.best = (success, mean)
            self.model.save(self.save_dir / "best_model")
        return True


def freeze_policy(model, frozen: bool) -> list[str]:
    """Fige (ou libère) tout ce qui décide de l'action : seul le critique (la valeur) apprend.

    Pour reprendre un modèle d'une phase précédente : son critique ne connaît pas la nouvelle tâche,
    et ses premières estimations fausses abîment la politique (transfert phase 2 → 3 : de 71 % à
    ~40 %). On l'échauffe d'abord, la politique figée. L'extracteur de caractéristiques, partagé
    par la politique et la valeur avec PPO, reste figé lui aussi. Rend les paramètres qui apprennent.
    """
    learning = []
    for name, param in model.policy.named_parameters():
        critic = name.startswith(("value_net.", "mlp_extractor.value_net.", "vf_features_extractor."))
        param.requires_grad = critic or not frozen
        if param.requires_grad:
            learning.append(name)
    return learning


def make_model(algo: str, env, gamma: float, seed: int, arch: str, ent_coef: float, device: str):
    """Algorithme `algo` avec le réseau `arch` (voir networks.py)."""
    net = policy_kwargs(arch)
    common = {"gamma": gamma, "seed": seed, "verbose": 0, "device": device, "policy_kwargs": net}
    if algo == "ppo":
        net["log_std_init"] = -0.5  # écart-type initial 0,6 au lieu de 1 : moins de chaos au début
        return PPO(
            "MlpPolicy",
            env,
            n_steps=1024,
            batch_size=256,
            n_epochs=10,
            learning_rate=3e-4,
            gae_lambda=0.95,
            clip_range=0.2,
            ent_coef=ent_coef,  # v5 : 0,005 par défaut, sinon l'écart-type s'effondre (v4)
            **common,
        )
    if algo == "td3":
        # bruit d'exploration gaussien sur l'action (SB3 n'en met aucun par défaut)
        noise = NormalActionNoise(mean=np.zeros(3), sigma=0.1 * np.ones(3))
        return TD3(
            "MlpPolicy",
            env,
            learning_rate=3e-4,
            buffer_size=1_000_000,
            learning_starts=10_000,
            batch_size=256,
            tau=0.005,
            policy_delay=2,
            action_noise=noise,
            **common,
        )
    return SAC(
        "MlpPolicy",
        env,
        learning_rate=3e-4,
        buffer_size=1_000_000,
        learning_starts=10_000,
        batch_size=256,
        tau=0.005,
        ent_coef="auto",
        **common,
    )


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
