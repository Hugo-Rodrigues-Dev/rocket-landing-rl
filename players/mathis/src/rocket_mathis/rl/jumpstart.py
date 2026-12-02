"""Jump start : un contrôleur « guide » pilote le début de chaque épisode d'entraînement, puis
l'agent prend la main jusqu'au bout. La part du guide diminue avec le curriculum jusqu'à 0.

Uchendu et al., « Jump-Start Reinforcement Learning » (ICML 2023) ; appliqué à l'atterrissage de
fusée par Jiang et al., « Rocket Landing Control with Random Annealing Jump Start RL » (IROS 2024).

Pourquoi plutôt que le curriculum de départ (config.EASY_START) : celui-ci pose la fusée à
quelques mètres du pont, lente, droite, réservoir plein, des états qu'un vrai vol ne traverse
jamais. Ici l'agent démarre dans des états réels : ceux que le PD traverse depuis un départ du
contrat, vagues, vitesse et carburant compris. En phase 3, PPO entraîné avec le curriculum de
départ plafonnait à 17 % ; le PD, lui, fait 90 %.

Le guide ne sert qu'à l'entraînement : ses décisions ne sont pas dans les données de PPO (elles
sont jouées dans reset), et l'évaluation du contrat se fait sans lui. La politique évaluée vole
seule, de bout en bout.

La passation se fait à une altitude tirée au hasard, uniforme entre un plancher qui monte avec la
difficulté et le plafond (au-dessus de tout départ) :
    difficulté 0 : passation entre 3 m et 130 m, le guide pilote souvent presque tout le vol ;
    difficulté 1 : plancher = plafond, pas de guide.
Une altitude plutôt qu'un nombre de pas : au-dessus de 3 m, le guide ne peut pas finir l'épisode.
"""

import gymnasium as gym

from rocket_mathis.control import SingleBurnController
from rocket_mathis.env.observation import decode

FLOOR = 3.0  # m, passation la plus basse (difficulté 0)
CEILING = 130.0  # m, au-dessus des départs du contrat (120 m au plus) : pas de guide


class JumpStart(gym.Wrapper):
    """Enveloppe d'entraînement : le guide vole jusqu'à l'altitude de passation, dans reset."""

    def __init__(self, env: gym.Env, guide=SingleBurnController, floor=FLOOR, ceiling=CEILING):
        super().__init__(env)
        self.guide, self.floor, self.ceiling = guide, floor, ceiling
        self._difficulty, self._mixed_band = 0.0, None
        self._start_difficulty = 0.0
        self.guided_steps = 0

    def set_difficulty(self, difficulty: float, mixed_band: float | None = None) -> None:
        """Même contrat que RocketLandingEnv.set_difficulty (CurriculumCallback), mais la difficulté
        règle la part du guide : les départs restent ceux du contrat."""
        self._difficulty, self._mixed_band = difficulty, mixed_band

    def handover_altitude(self, difficulty: float, rng) -> float:
        low = self.floor + min(max(difficulty, 0.0), 1.0) * (self.ceiling - self.floor)
        return float(rng.uniform(low, self.ceiling))

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        rng = self.env.unwrapped.np_random
        d = self._difficulty
        if self._mixed_band is not None:  # comme RocketLandingEnv : la moitié dans la tranche haute
            low = max(0.0, d - self._mixed_band) if rng.uniform() < 0.5 else 0.0
            d = rng.uniform(low, d)
        self._start_difficulty = float(d)
        altitude = self.handover_altitude(d, rng)
        guide = self.guide(self.env.unwrapped.config)
        self.guided_steps = 0
        while decode(obs)["position"][2] > altitude:
            obs, _, terminated, truncated, info = self.env.step(guide(obs))
            self.guided_steps += 1
            if terminated or truncated:  # rare (le guide ne descend pas sous 3 m) : départ sans guide
                obs, info = self.env.reset()
                break
        return obs, {**info, "start_difficulty": self._start_difficulty, "guided_steps": self.guided_steps}

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        info["start_difficulty"] = self._start_difficulty
        return obs, reward, terminated, truncated, info
