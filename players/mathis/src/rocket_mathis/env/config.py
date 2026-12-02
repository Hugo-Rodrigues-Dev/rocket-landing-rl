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
    "heading_frame",
    "rcs_phase",  # actionneurs disponibles : fixent la taille des actions, donc le modèle
    "wave_curriculum",
}


@dataclass(frozen=True)
class EnvConfig:
    phase: int = (
        0  # 0 : barge immobile, 1 : barge mobile, 2 : + carburant, poussée minimale, RCS, 3 : + vagues
    )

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

    # Phase 2 (contrat) : carburant limité, la masse diminue ; le moteur tourne à 60 % au moins,
    # le vol stationnaire devient impossible. Réservoir vide = moteur éteint.
    # 50 kg : proposition de contrat v2 (80 kg dans le contrat actuel, `--set fuel_mass=80`). Un PD
    # qui n'allume qu'une fois valide la phase avec 50 kg, un PD qui rallume sans cesse échoue.
    fuel_mass: float = 50.0  # kg au départ, en plus de la masse à vide
    isp: float = 300.0  # s : consommation ṁ = T / (isp · g)
    min_throttle: float = 0.6  # fraction de T_MAX quand le moteur tourne

    # RCS : couples purs (repère de la fusée) en tangage, lacet et roulis, sans carburant.
    # Proposition de contrat v2 : dès la phase 2, car le moteur peut y être éteint et la tuyère
    # n'agit alors plus. Le contrat actuel les donne en phase 4 (`--set rcs_phase=4`).
    rcs_phase: int = 2
    rcs_torque: tuple[float, float, float] = (1000.0, 1000.0, 100.0)  # N·m

    # Phase 3 (contrat) : vagues. Le pont monte et descend, et bascule autour de son centre en
    # roulis et en tangage ; mouvements sinusoïdaux, phases tirées au hasard à chaque épisode.
    wave_heave: float = 0.5  # m, amplitude verticale
    wave_heave_period: float = 8.0  # s
    wave_tilt_deg: float = 2.1  # amplitude en roulis et en tangage : 3° au plus en combinant (contrat, PR #8)
    wave_tilt_period: tuple[float, float] = (6.0, 10.0)  # s, tirée au hasard pour chaque axe
    # Curriculum (choix de l'agent) : l'amplitude des vagues grandit avec la difficulté, de 0 au
    # départ facile jusqu'au contrat. Sans cela, PPO restait bloqué au niveau 0,2-0,3 : à quelques
    # mètres d'un pont qui monte et penche, sans vol stationnaire possible, le départ « facile »
    # ne l'était plus.
    wave_curriculum: bool = True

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
    # Cône d'approche : l'altitude « utile » pour descendre est h − cône × (distance à l'axe − rayon).
    # Loin de l'axe, la descente ralentit puis s'arrête jusqu'au recentrage (étape 6 : sans cône,
    # PPO descendait à 15 m/s à 20 m du pont et finissait à l'eau). 0 = sans cône.
    ref_cone_slope: float = 1.5  # m d'altitude par m d'écart horizontal
    ref_cone_radius: float = 2.0  # m, tolérance autour de l'axe
    # Phase 2 : la poussée minimale freine déjà d'au moins 1,1 m/s². Le profil linéaire ci-dessus
    # ne demande presque plus de freinage près du pont (0,25 m/s² à 1 m/s) : impossible à suivre
    # sans couper et rallumer sans cesse, d'où des atterrissages durs. On suit donc un freinage à
    # décélération constante, v = √(v_min² + 2·a·h), tenable moteur allumé de 60 à 100 %
    # (un seul allumage, comme le Falcon 9). 0 = profil linéaire aussi en phase 2.
    ref_braking_accel: float = 2.5  # m/s², à partir de la phase 2

    # Observation : vecteurs exprimés dans le repère de cap de la fusée (tourné autour de la
    # verticale pour suivre son axe x). La tuyère agit alors directement sur ce qu'elle voit,
    # quel que soit le roulis du départ (0 à 360°). False = repère du monde.
    heading_frame: bool = True

    # Φ(s) = −(w_vel·‖v − v_ref‖ + w_pos·‖Δp‖ + w_tilt·inclinaison + w_omega·‖ω‖) + w_feet·pieds posés.
    # Guidage par potentiel (Ng et al. 1999) : il ne change pas la politique optimale.
    w_vel: float = 1.0  # par m/s d'écart à v_ref
    w_pos: float = 0.2  # par m
    w_tilt: float = 10.0  # par rad
    w_omega: float = 5.0  # par rad/s
    w_feet: float = 2.5  # par pied posé sur le pont
    # Phase 2 : coût du carburant brûlé. Sans lui, le carburant ne coûte qu'à travers l'échec quand
    # le réservoir se vide, trop tard pour être appris : PPO pulsait (~9 allumages) et échouait à 50 kg.
    w_fuel: float = 1.0  # par kg brûlé (un vol à un seul allumage en brûle ~38)
    # Contact (phase 3, à l'idée de la récompense terminale de Quentin) : sous ref_contact_height,
    # Φ pénalise aussi l'inclinaison et la rotation par rapport au pont, et le glissement latéral.
    # Au premier contact, un bonus récompense un toucher aligné, sans glissement et doux.
    # Les échecs restants (PD comme PPO) sont des fusées qui touchent en glissant ou de travers,
    # puis basculent. 0 = sans (valeurs par défaut, comportement des étapes précédentes).
    ref_contact_height: float = 5.0  # m, la pénalité monte de 0 (à cette hauteur) à 1 (au pont)
    w_deck_tilt: float = 0.0  # par rad d'inclinaison par rapport au pont
    w_deck_omega: float = 0.0  # par rad/s de rotation par rapport au pont
    w_drift: float = 0.0  # par m/s de vitesse horizontale par rapport au pont
    w_touch: float = 0.0  # bonus au premier contact, × qualité ∈ [0, 1]

    # Fin d'épisode. Un échec n'est pas plat : toucher à 3 m/s vaut mieux que s'écraser.
    landed_reward: float = 100.0
    precision_bonus: float = 50.0  # en plus, au centre exact (0 au bord du pont)
    failure_reward: float = -100.0  # crash, eau, hors zone, temps écoulé
    hard_landing_reward: float = -50.0  # au seuil de 2 m/s…
    hard_landing_slope: float = -10.0  # … puis par m/s en plus, sans descendre sous failure_reward

    @property
    def has_drift(self) -> bool:
        """Barge qui dérive : à partir de la phase 1."""
        return self.phase >= 1

    @property
    def has_rcs(self) -> bool:
        return self.phase >= self.rcs_phase

    @property
    def has_waves(self) -> bool:
        """Pont qui monte, descend et bascule : à partir de la phase 3."""
        return self.phase >= 3

    @property
    def has_fuel(self) -> bool:
        """Carburant et poussée minimale : à partir de la phase 2."""
        return self.phase >= 2

    def reference_velocity(self, rel_pos: np.ndarray) -> np.ndarray:
        """v_ref en un point (bas des pieds − centre du pont), en m/s, par rapport à la barge."""
        x, y, altitude = rel_pos
        off_axis = max(0.0, math.hypot(x, y) - self.ref_cone_radius)
        excess = altitude - self.ref_cone_slope * off_axis  # hauteur au-dessus du cône
        if excess >= 0 and self.has_fuel and self.ref_braking_accel > 0:  # freinage constant
            braking = math.sqrt(self.ref_descent_min**2 + 2 * self.ref_braking_accel * excess)
            vz = -min(braking, self.ref_descent_max)
        elif excess >= 0:
            vz = -min(max(self.ref_descent_gain * excess, self.ref_descent_min), self.ref_descent_max)
        else:  # sous le cône : la descente s'annule progressivement (continu en 0)
            vz = -max(0.0, self.ref_descent_min + self.ref_descent_gain * excess)
        vx, vy = -self.ref_horizontal_gain * x, -self.ref_horizontal_gain * y
        speed = math.hypot(vx, vy)
        if speed > self.ref_horizontal_max:
            vx, vy = vx * self.ref_horizontal_max / speed, vy * self.ref_horizontal_max / speed
        return np.array([vx, vy, vz])

    def at_difficulty(self, difficulty: float) -> "EnvConfig":
        """Départ interpolé entre EASY_START (0) et ce config (1). Seuls le départ et, avec
        wave_curriculum, l'amplitude des vagues (0 → contrat) changent."""
        d = min(max(difficulty, 0.0), 1.0)

        def mix(easy, full):
            if isinstance(full, tuple):
                return tuple(e + d * (f - e) for e, f in zip(easy, full, strict=True))
            return easy + d * (full - easy)

        easy = dict(EASY_START)
        if self.wave_curriculum:
            easy |= {"wave_heave": 0.0, "wave_tilt_deg": 0.0}
        return replace(self, **{k: mix(v, getattr(self, k)) for k, v in easy.items()})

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
            elif isinstance(current, bool):
                if value.lower() not in {"true", "false", "1", "0"}:
                    raise ValueError(f"{key} attend true ou false")
                changes[key] = value.lower() in {"true", "1"}
            else:
                changes[key] = type(current)(value)
        return replace(self, **changes)


def add_config_args(parser: argparse.ArgumentParser) -> None:
    """Options communes aux scripts : phase du contrat et modifications de EnvConfig."""
    parser.add_argument("--phase", type=int, default=0)
    parser.add_argument("--set", nargs="+", default=[], metavar="CHAMP=VALEUR", help="modifie EnvConfig")


def config_from_args(args: argparse.Namespace) -> EnvConfig:
    return EnvConfig(phase=args.phase).with_overrides(args.set)
