"""Le vent (phase 4) : un vent moyen et des rafales, qui poussent la fusée par la traînée.

Contrat : vent moyen de 0 à 8 m/s dans une direction au hasard, rafales de ± 3 m/s, traînée
½ ρ C_d A v² (ρ = 1,225, C_d = 1, A = 10 m²). Le contrat ne précise pas la vitesse prise en compte :
on applique la traînée au vent horizontal par rapport à la fusée, sur son flanc (10 m², la surface
de profil ; vue de dessous, la fusée offre bien moins). La force s'applique au centre de masse,
sans couple.

Les rafales suivent un processus d'Ornstein-Uhlenbeck par axe horizontal, borné à 3 m/s.
"""

import mujoco
import numpy as np

from rocket_mathis.sim.barge import clip_norm

AIR_DENSITY = 1.225  # kg/m³


class Wind:
    def __init__(self, body: int):
        self.body = body  # corps poussé par le vent (la fusée)
        self.mean = np.zeros(2)  # vent moyen de l'épisode (m/s, monde)
        self.gust = np.zeros(2)  # rafale du moment (m/s)

    @property
    def velocity(self) -> np.ndarray:
        """Vent horizontal du moment (m/s, monde)."""
        return self.mean + self.gust

    def reset(self, config, rng: np.random.Generator) -> None:
        """Tire le vent moyen et la rafale de départ de l'épisode (rien avant la phase 4)."""
        self.mean[:], self.gust[:] = 0.0, 0.0
        if config.has_wind:
            w = config.wind
            direction = rng.uniform(0, 2 * np.pi)
            self.mean = rng.uniform(*w.mean_speed) * np.array([np.cos(direction), np.sin(direction)])
            std = w.gust / 2  # loi stationnaire : 95 % des rafales sous la borne
            self.gust = clip_norm(rng.normal(0, std, size=2), w.gust)

    def update(self, config, rng: np.random.Generator, dt: float) -> None:
        """Rafale : Ornstein-Uhlenbeck, tirée une fois par décision."""
        if config.has_wind:
            w = config.wind
            sigma = w.gust / 2 * np.sqrt(2 * w.gust_rate)  # écart-type stationnaire : gust / 2
            g = self.gust - w.gust_rate * self.gust * dt + sigma * np.sqrt(dt) * rng.normal(size=2)
            self.gust = clip_norm(g, w.gust)

    def drag(self, config, rocket_velocity: np.ndarray) -> np.ndarray:
        """Force de traînée horizontale (N, monde) sur une fusée qui va à `rocket_velocity`."""
        if not config.has_wind:
            return np.zeros(2)
        relative = self.velocity - rocket_velocity[:2]  # vent vu par la fusée
        w = config.wind
        return 0.5 * AIR_DENSITY * w.drag_coefficient * w.area * np.linalg.norm(relative) * relative

    def apply(self, config, data: mujoco.MjData) -> None:
        """Écrit la traînée du moment sur la fusée (gardée jusqu'à la décision suivante)."""
        data.xfrc_applied[self.body, :2] = self.drag(config, data.qvel[:3])
