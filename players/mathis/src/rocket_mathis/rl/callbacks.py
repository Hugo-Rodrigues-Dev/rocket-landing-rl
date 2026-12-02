"""Callbacks d'entraînement : curriculum de départ et évaluation périodique (meilleur modèle)."""

from collections import Counter, deque
from pathlib import Path

import numpy as np
from stable_baselines3.common.callbacks import BaseCallback

from rocket_mathis.env import RocketLandingEnv
from rocket_mathis.env.outcomes import OUTCOMES
from rocket_mathis.evaluation.evaluate import play
from rocket_mathis.rl.models import deterministic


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
        self.contract_step: int | None = None  # pas où le curriculum atteint les départs du contrat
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
            if self.difficulty >= 1.0:
                self.contract_step = self.num_timesteps
        return True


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
