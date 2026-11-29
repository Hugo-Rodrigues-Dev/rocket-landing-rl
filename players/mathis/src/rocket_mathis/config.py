"""Paramètres de l'environnement. Valeurs par défaut = contrat (CONTRACT.md).

Les choix de récompense sont expliqués dans le README (étape 6). Pour une ablation, on change
un champ : `EnvConfig(gamma=0.995)`, ou `train.py --set gamma=0.995`.
"""

import argparse
import math
from dataclasses import dataclass, fields, replace

import numpy as np

# Départ facile (difficulté 0) : quelques mètres au-dessus de la cible, droit et lent,
# pour que l'agent découvre l'atterrissage dès le début.
EASY_START = {
    "altitude": (2.0, 6.0),
    "offset_radius": 1.0,
    "vertical_speed": (-1.5, -0.5),
    "horizontal_speed": 0.2,
    "max_tilt_deg": 1.0,
    "max_angular_speed": 0.01,
}


# Choix de l'agent, libres (contrat : ≤ 20 Hz) ; tout le reste définit la tâche.
# Les champs ref_* et w_* (guidage) en font aussi partie.
AGENT_FIELDS = {
    "control_dt",
    "gamma",
    "landed_reward",
    "precision_bonus",
    "failure_reward",
    "hard_landing_reward",
    "hard_landing_slope",
}


@dataclass(frozen=True)
class EnvConfig:
    phase: int = 0  # 0 : barge immobile, 1 : barge mobile

    # Temps. 10 Hz plutôt que 20 : deux fois moins de décisions entre un choix et ses
    # conséquences, sans perte de contrôle (le PD réussit toujours 100 %).
    control_dt: float = 0.1
    max_time: float = 30.0

    # Départ (tiré au hasard à chaque reset)
    altitude: tuple[float, float] = (80.0, 120.0)  # bas des pieds au-dessus du pont (m)
    offset_radius: float = 30.0  # décalage horizontal (m)
    vertical_speed: tuple[float, float] = (-15.0, -5.0)  # m/s
    horizontal_speed: float = 3.0  # m/s
    max_tilt_deg: float = 10.0
    max_angular_speed: float = 0.1  # rad/s, en tangage et en lacet (pas de roulis)

    # Barge mobile (phase 1) : vitesse visée d'Ornstein-Uhlenbeck (tirée à chaque décision),
    # que la barge suit avec une accélération limitée, comme un vrai navire.
    barge_theta: float = 0.5  # 1/s, rappel vers 0
    barge_sigma: float = 1.0  # m/s/√s
    barge_max_speed: float = 3.0  # m/s
    barge_max_accel: float = 0.5  # m/s²

    # Fins d'épisode. Le moteur s'éteint au premier contact d'un pied, comme le Falcon 9.
    landed_speed: float = 0.2  # m/s
    landed_angular_speed: float = 0.1  # rad/s
    hard_landing_speed: float = 2.0  # m/s, vitesse verticale au premier contact
    max_distance: float = 100.0  # m, horizontal
    max_altitude: float = 200.0  # m
    max_flight_tilt_deg: float = 60.0

    # Récompense : R = γ·Φ(s') − Φ(s) + R_fin.
    # γ = 0,998 : horizon effectif ≈ 500 décisions (50 s). Avec 0,995 à 20 Hz (10 s), le +100
    # d'un atterrissage dans 19 s ne pesait que 15 % vu du départ.
    gamma: float = 0.998

    # Champ de vitesse de référence v_ref(position) : descendre vite en haut, freiner en bas,
    # rejoindre l'axe du pont avant de toucher. Le PD suit la même loi verticale.
    ref_descent_gain: float = 0.25  # 1/s : v_ref verticale = −gain × altitude…
    ref_descent_min: float = 0.6  # m/s  … bornée à [min, max]
    ref_descent_max: float = 15.0  # m/s
    ref_horizontal_gain: float = 0.3  # 1/s : v_ref horizontale = −gain × écart…
    ref_horizontal_max: float = 6.0  # m/s  … bornée

    # Φ(s) = −(w_vel·‖v − v_ref‖ + w_pos·‖Δp‖ + w_tilt·inclinaison + w_omega·‖ω‖) + w_feet·pieds posés.
    # Guidage par potentiel (Ng et al. 1999) : il ne change pas la politique optimale.
    w_vel: float = 1.0  # par m/s d'écart à v_ref
    w_pos: float = 0.2  # par m
    w_tilt: float = 10.0  # par rad
    w_omega: float = 5.0  # par rad/s
    w_feet: float = 2.5  # par pied posé sur le pont

    # Fin d'épisode. Un échec n'est pas plat : toucher à 3 m/s vaut mieux que s'écraser.
    landed_reward: float = 100.0
    precision_bonus: float = 50.0  # en plus, au centre exact (0 au bord du pont)
    failure_reward: float = -100.0  # crash, eau, hors zone, temps écoulé
    hard_landing_reward: float = -50.0  # au seuil de 2 m/s…
    hard_landing_slope: float = -10.0  # … puis par m/s en plus, sans descendre sous failure_reward

    def reference_velocity(self, rel_pos: np.ndarray) -> np.ndarray:
        """v_ref en un point (bas des pieds − centre du pont), en m/s, par rapport à la barge."""
        x, y, altitude = rel_pos
        vz = -min(max(self.ref_descent_gain * altitude, self.ref_descent_min), self.ref_descent_max)
        vx, vy = -self.ref_horizontal_gain * x, -self.ref_horizontal_gain * y
        speed = math.hypot(vx, vy)
        if speed > self.ref_horizontal_max:
            vx, vy = vx * self.ref_horizontal_max / speed, vy * self.ref_horizontal_max / speed
        return np.array([vx, vy, vz])

    def at_difficulty(self, difficulty: float) -> "EnvConfig":
        """Départ interpolé entre EASY_START (0) et ce config (1). Seul le départ change."""
        d = min(max(difficulty, 0.0), 1.0)

        def mix(easy, full):
            if isinstance(full, tuple):
                return tuple(e + d * (f - e) for e, f in zip(easy, full, strict=True))
            return easy + d * (full - easy)

        return replace(self, **{k: mix(v, getattr(self, k)) for k, v in EASY_START.items()})

    def contract(self) -> "EnvConfig":
        """La tâche du contrat (départs, barge, fins d'épisode, temps), avec les choix de l'agent
        de ce config (fréquence de décision, γ, récompense). Sert à l'évaluation finale : une
        ablation de récompense est jugée sur la vraie tâche, jamais sur une tâche modifiée."""
        agent = {
            f.name: getattr(self, f.name)
            for f in fields(self)
            if f.name in AGENT_FIELDS or f.name.startswith(("ref_", "w_"))
        }
        return replace(EnvConfig(phase=self.phase), **agent)

    def with_overrides(self, assignments: list[str]) -> "EnvConfig":
        """`["gamma=0.995", "w_pos=0"]` → nouveau config, pour les ablations en ligne de commande."""
        names = {f.name for f in fields(self)}
        changes = {}
        for item in assignments:
            key, _, value = item.partition("=")
            if key not in names:
                raise KeyError(f"paramètre inconnu : {key}")
            current = getattr(self, key)
            if isinstance(current, tuple):
                values = tuple(float(v) for v in value.split(","))
                if len(values) != len(current):
                    raise ValueError(f"{key} attend {len(current)} valeurs séparées par des virgules")
                changes[key] = values
            else:
                changes[key] = type(current)(value)
        return replace(self, **changes)


def add_config_args(parser: argparse.ArgumentParser) -> None:
    """Options communes aux scripts : phase du contrat et modifications de EnvConfig."""
    parser.add_argument("--phase", type=int, default=0)
    parser.add_argument("--set", nargs="+", default=[], metavar="CHAMP=VALEUR", help="modifie EnvConfig")


def config_from_args(args: argparse.Namespace) -> EnvConfig:
    return EnvConfig(phase=args.phase).with_overrides(args.set)
