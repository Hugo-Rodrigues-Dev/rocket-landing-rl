"""Paramètres de l'environnement, regroupés par thème. Valeurs par défaut = contrat (CONTRACT.md).

    EnvConfig(phase=3)                                   # la tâche du contrat en phase 3
    EnvConfig(phase=2).with_overrides(["w_fuel=2"])      # ablation (train.py --set w_fuel=2)
    config.fuel.mass, config.reward.w_fuel, config.waves.tilt_deg

Deux natures de réglages :
- la tâche (contrat) : départ, barge, carburant, vagues, fins d'épisode, couples des RCS ;
- les choix de l'agent, libres : fréquence de décision, repère d'observation, guidage, récompense,
  curriculum sur les vagues, phase d'apparition des RCS (elle fixe la taille des actions).
`contract()` garde les choix de l'agent et remet la tâche du contrat : une ablation de récompense
est jugée sur la vraie tâche.

Les choix de récompense sont expliqués dans le README (étape 6).
"""

import argparse
import math
from dataclasses import dataclass, field, fields, is_dataclass, replace

import numpy as np

# ---------------------------------------------------------------------------- la tâche


@dataclass(frozen=True)
class StartConfig:
    """Départ, tiré au hasard à chaque épisode."""

    altitude: tuple[float, float] = (80.0, 120.0)  # bas des pieds au-dessus du pont (m)
    offset_radius: float = 30.0  # décalage horizontal (m)
    vertical_speed: tuple[float, float] = (-15.0, -5.0)  # m/s
    horizontal_speed: float = 3.0  # m/s
    max_tilt_deg: float = 10.0
    max_angular_speed: float = 0.1  # rad/s, en tangage et en lacet (pas de roulis)


# Départ facile (difficulté 0 du curriculum) : quelques mètres au-dessus de la cible, droit et lent,
# pour que l'agent découvre l'atterrissage dès le début.
EASY_START = StartConfig(
    altitude=(2.0, 6.0),
    offset_radius=1.0,
    vertical_speed=(-1.5, -0.5),
    horizontal_speed=0.2,
    max_tilt_deg=1.0,
    max_angular_speed=0.01,
)


@dataclass(frozen=True)
class BargeConfig:
    """Barge mobile (phase 1) : vitesse visée d'Ornstein-Uhlenbeck (tirée à chaque décision), que la
    barge suit avec une accélération limitée, comme un vrai navire."""

    theta: float = 0.5  # 1/s, rappel vers 0
    sigma: float = 1.0  # m/s/√s
    max_speed: float = 3.0  # m/s
    max_accel: float = 0.5  # m/s²


@dataclass(frozen=True)
class FuelConfig:
    """Phase 2 : carburant limité, la masse diminue ; le moteur tourne à 60 % au moins, le vol
    stationnaire devient impossible. Réservoir vide = moteur éteint. 50 kg (contrat v2) : un PD
    qui n'allume qu'une fois valide la phase, un PD qui rallume sans cesse échoue."""

    mass: float = 50.0  # kg au départ, en plus de la masse à vide
    isp: float = 300.0  # s : consommation ṁ = T / (isp · g)
    min_throttle: float = 0.6  # fraction de T_MAX quand le moteur tourne


@dataclass(frozen=True)
class WavesConfig:
    """Phase 3 : le pont monte et descend, et bascule autour de son centre en roulis et en tangage ;
    mouvements sinusoïdaux, phases tirées au hasard à chaque épisode."""

    heave: float = 0.5  # m, amplitude verticale
    heave_period: float = 8.0  # s
    tilt_deg: float = 2.1  # amplitude en roulis et en tangage : 3° au plus en combinant (contrat)
    tilt_period: tuple[float, float] = (6.0, 10.0)  # s, tirée au hasard pour chaque axe
    # Choix de l'agent : l'amplitude grandit avec la difficulté du curriculum, de 0 au départ facile
    # jusqu'au contrat (sans cela, le départ « facile » au-dessus d'un pont qui bouge ne l'était plus).
    curriculum: bool = True


@dataclass(frozen=True)
class WindConfig:
    """Phase 4 : vent moyen tiré à chaque épisode, rafales, traînée sur le flanc de la fusée."""

    mean_speed: tuple[float, float] = (0.0, 8.0)  # m/s, direction au hasard
    gust: float = 3.0  # m/s, borne des rafales
    gust_rate: float = 0.5  # 1/s, rappel des rafales (elles changent en quelques secondes)
    drag_coefficient: float = 1.0
    area: float = 10.0  # m²
    # Choix de l'agent : le vent grandit avec la difficulté du curriculum, comme les vagues.
    curriculum: bool = True


@dataclass(frozen=True)
class EndConfig:
    """Fins d'épisode. Le moteur s'éteint au premier contact d'un pied, comme le Falcon 9."""

    landed_speed: float = 0.2  # m/s
    landed_angular_speed: float = 0.1  # rad/s
    hard_landing_speed: float = 2.0  # m/s, vitesse verticale au premier contact
    max_distance: float = 100.0  # m, horizontal
    max_altitude: float = 200.0  # m
    max_flight_tilt_deg: float = 60.0
    max_time: float = 30.0  # s


# ---------------------------------------------------------------------------- les choix de l'agent


@dataclass(frozen=True)
class GuidanceConfig:
    """Champ de vitesse de référence v_ref(position) : descendre vite en haut, freiner en bas,
    rejoindre l'axe du pont avant de toucher. Le PD suit la même loi verticale."""

    descent_gain: float = 0.25  # 1/s : v_ref verticale = −gain × altitude…
    descent_min: float = 0.6  # m/s  … bornée à [min, max]
    descent_max: float = 15.0  # m/s
    horizontal_gain: float = 0.3  # 1/s : v_ref horizontale = −gain × écart…
    horizontal_max: float = 6.0  # m/s  … bornée
    # Cône d'approche : l'altitude « utile » pour descendre est h − cône × (distance à l'axe − rayon).
    # Loin de l'axe, la descente ralentit puis s'arrête jusqu'au recentrage (étape 6 : sans cône,
    # PPO descendait à 15 m/s à 20 m du pont et finissait à l'eau). 0 = sans cône.
    cone_slope: float = 1.5  # m d'altitude par m d'écart horizontal
    cone_radius: float = 2.0  # m, tolérance autour de l'axe
    # Phase 2 : la poussée minimale freine déjà d'au moins 1,1 m/s². Le profil linéaire ne demande
    # presque plus de freinage près du pont : impossible à suivre sans couper et rallumer sans
    # cesse. On suit donc un freinage à décélération constante, v = √(v_min² + 2·a·h), tenable
    # moteur allumé de 60 à 100 %. 0 = profil linéaire aussi en phase 2.
    braking_accel: float = 2.5  # m/s², à partir de la phase 2
    # Termes de contact de la récompense (RewardConfig.w_deck_*, w_drift) : ils montent de 0 à
    # cette hauteur jusqu'à 1 au pont.
    contact_height: float = 5.0  # m


@dataclass(frozen=True)
class RewardConfig:
    """R = γ·Φ(s') − Φ(s) + R_fin − coût du carburant.

    Φ(s) = −(w_vel·‖v − v_ref‖ + w_pos·‖Δp‖ + w_tilt·inclinaison + w_omega·‖ω‖) + w_feet·pieds posés,
    moins les termes de contact. Guidage par potentiel (Ng et al. 1999) : il ne change pas la
    politique optimale. Un échec n'est pas plat : toucher à 3 m/s vaut mieux que s'écraser.
    """

    # γ = 0,998 : horizon effectif ≈ 500 décisions (50 s). Avec 0,995 à 20 Hz (10 s), le +100
    # d'un atterrissage dans 19 s ne pesait que 15 % vu du départ.
    gamma: float = 0.998
    w_vel: float = 1.0  # par m/s d'écart à v_ref
    w_pos: float = 0.2  # par m
    w_tilt: float = 10.0  # par rad
    w_omega: float = 5.0  # par rad/s
    w_feet: float = 2.5  # par pied posé sur le pont
    # Phase 2 : coût du carburant brûlé. Sans lui, le carburant ne coûte qu'à travers l'échec quand
    # le réservoir se vide, trop tard pour être appris : PPO pulsait (~9 allumages) et échouait à 50 kg.
    w_fuel: float = 1.0  # par kg brûlé (un vol à un seul allumage en brûle ~38)
    # Contact (phase 3, à l'idée de la récompense terminale de Quentin) : près du pont, Φ pénalise
    # l'inclinaison et la rotation par rapport au pont, et le glissement latéral ; au premier contact,
    # un bonus récompense un toucher aligné, sans glissement et doux. 0 = sans (par défaut).
    w_deck_tilt: float = 0.0  # par rad d'inclinaison par rapport au pont
    w_deck_omega: float = 0.0  # par rad/s de rotation par rapport au pont
    w_drift: float = 0.0  # par m/s de vitesse horizontale par rapport au pont
    w_touch: float = 0.0  # bonus au premier contact, × qualité ∈ [0, 1]
    # Efficacité, versée seulement si la fusée est posée (rater n'est jamais plus rentable) :
    # - vol court : bonus plein si le premier contact arrive avant quick_time[0] s, nul après
    #   quick_time[1] (PD à un seul allumage : 9 à 11 s ; PPO de phase 2 : 7,6 à 10,4 s) ;
    # - stabilisation rapide : bonus plein si la fusée est immobile dès le contact, nul après
    #   settle_time s (PD : 0,1 à 2 s ; PPO : 0,2 à 3 s). Moteur et RCS sont coupés au contact :
    #   seule la qualité du toucher (vitesse, glissement, alignement) la raccourcit.
    # Le carburant est déjà compté pendant le vol (w_fuel). 0 = sans (par défaut).
    w_quick: float = 0.0
    quick_time: tuple[float, float] = (6.0, 14.0)  # s
    w_settle: float = 0.0
    settle_time: float = 3.0  # s
    # Fin d'épisode
    landed_reward: float = 100.0
    precision_bonus: float = 50.0  # en plus, au centre exact (0 au bord du pont)
    failure_reward: float = -100.0  # crash, eau, hors zone, temps écoulé
    hard_landing_reward: float = -50.0  # au seuil de 2 m/s…
    hard_landing_slope: float = -10.0  # … puis par m/s en plus, sans descendre sous failure_reward


# ---------------------------------------------------------------------------- l'ensemble


@dataclass(frozen=True)
class EnvConfig:
    # 0 : barge immobile, 1 : barge mobile, 2 : + carburant, poussée minimale, RCS, 3 : + vagues,
    # 4 : + vent
    phase: int = 0

    # Choix de l'agent. 10 Hz plutôt que 20 : deux fois moins de décisions entre un choix et ses
    # conséquences, sans perte de contrôle (le PD réussit toujours 100 %). Contrat : ≤ 20 Hz.
    control_dt: float = 0.1
    # Observation dans le repère de cap de la fusée (tourné autour de la verticale pour suivre son
    # axe x) : la tuyère agit directement sur ce qu'elle voit, quel que soit le roulis du départ.
    heading_frame: bool = True
    # Phase d'apparition des RCS (contrat v2 : 2). Elle fixe la taille des actions, donc le modèle.
    rcs_phase: int = 2
    # Observations du freinage (3 de plus, observation de 35 valeurs) : décélération nécessaire pour
    # s'arrêter au pont, poussée correspondante, marge de temps pour rattraper l'écart latéral. Ce
    # sont les grandeurs qui décident de l'allumage du PD ; l'agent apprend seul quoi en faire.
    obs_braking: bool = False
    # Moteur à hystérésis (phase 2) : il s'allume au-dessus de +h et ne s'éteint qu'en dessous de −h
    # (entre les deux, il garde son état, à la poussée minimale s'il tourne). 0 = seuil à 0 : le
    # bruit d'exploration fait clignoter le moteur autour du seuil.
    engine_hysteresis: float = 0.0
    # Un seul allumage, comme le landing burn d'un Falcon 9 (phase 2) : une fois allumé, le moteur
    # tourne jusqu'au contact (une commande sous 0 donne la poussée minimale). Le contrat permet de
    # rallumer, c'est un choix plus strict, gardé par contract(). L'agent sait si le moteur tourne :
    # le carburant observé passe sous 1 au premier allumage et ne fait que baisser ensuite.
    single_burn: bool = False

    # La tâche
    rcs_torque: tuple[float, float, float] = (1000.0, 1000.0, 100.0)  # N·m, couples purs, sans carburant
    start: StartConfig = field(default_factory=StartConfig)
    barge: BargeConfig = field(default_factory=BargeConfig)
    fuel: FuelConfig = field(default_factory=FuelConfig)
    waves: WavesConfig = field(default_factory=WavesConfig)
    wind: WindConfig = field(default_factory=WindConfig)
    end: EndConfig = field(default_factory=EndConfig)

    # Les choix de l'agent
    guidance: GuidanceConfig = field(default_factory=GuidanceConfig)
    reward: RewardConfig = field(default_factory=RewardConfig)

    # ------------------------------------------------------------------ phases

    @property
    def has_drift(self) -> bool:
        """Barge qui dérive : à partir de la phase 1."""
        return self.phase >= 1

    @property
    def has_fuel(self) -> bool:
        """Carburant et poussée minimale : à partir de la phase 2."""
        return self.phase >= 2

    @property
    def has_rcs(self) -> bool:
        return self.phase >= self.rcs_phase

    @property
    def has_waves(self) -> bool:
        """Pont qui monte, descend et bascule : à partir de la phase 3."""
        return self.phase >= 3

    @property
    def has_wind(self) -> bool:
        """Vent et rafales : à partir de la phase 4."""
        return self.phase >= 4

    # ------------------------------------------------------------------ guidage

    def reference_velocity(self, rel_pos: np.ndarray) -> np.ndarray:
        """v_ref en un point (bas des pieds − centre du pont), en m/s, par rapport à la barge."""
        g = self.guidance
        x, y, altitude = rel_pos
        off_axis = max(0.0, math.hypot(x, y) - g.cone_radius)
        excess = altitude - g.cone_slope * off_axis  # hauteur au-dessus du cône
        if excess >= 0 and self.has_fuel and g.braking_accel > 0:  # freinage constant
            braking = math.sqrt(g.descent_min**2 + 2 * g.braking_accel * excess)
            vz = -min(braking, g.descent_max)
        elif excess >= 0:
            vz = -min(max(g.descent_gain * excess, g.descent_min), g.descent_max)
        else:  # sous le cône : la descente s'annule progressivement (continu en 0)
            vz = -max(0.0, g.descent_min + g.descent_gain * excess)
        vx, vy = -g.horizontal_gain * x, -g.horizontal_gain * y
        speed = math.hypot(vx, vy)
        if speed > g.horizontal_max:
            vx, vy = vx * g.horizontal_max / speed, vy * g.horizontal_max / speed
        return np.array([vx, vy, vz])

    # ------------------------------------------------------------------ variantes

    def at_difficulty(self, difficulty: float) -> "EnvConfig":
        """Départ interpolé entre EASY_START (0) et ce config (1). Seuls le départ et, avec
        waves.curriculum, l'amplitude des vagues (0 → contrat) changent."""
        d = min(max(difficulty, 0.0), 1.0)

        def mix(easy, full):
            if isinstance(full, tuple):
                return tuple(e + d * (f - e) for e, f in zip(easy, full, strict=True))
            return easy + d * (full - easy)

        start = StartConfig(
            **{
                f.name: mix(getattr(EASY_START, f.name), getattr(self.start, f.name))
                for f in fields(StartConfig)
            }
        )
        waves = self.waves
        if waves.curriculum:
            waves = replace(waves, heave=mix(0.0, waves.heave), tilt_deg=mix(0.0, waves.tilt_deg))
        wind = self.wind
        if wind.curriculum:
            wind = replace(wind, mean_speed=mix((0.0, 0.0), wind.mean_speed), gust=mix(0.0, wind.gust))
        return replace(self, start=start, waves=waves, wind=wind)

    def contract(self) -> "EnvConfig":
        """La tâche du contrat (départ, barge, carburant, vagues, fins d'épisode), avec les choix de
        l'agent de ce config (fréquence, repère, guidage, récompense, curriculum des vagues). Sert à
        l'évaluation finale : une ablation de récompense est jugée sur la vraie tâche."""
        return replace(
            EnvConfig(phase=self.phase),
            control_dt=self.control_dt,
            heading_frame=self.heading_frame,
            rcs_phase=self.rcs_phase,
            obs_braking=self.obs_braking,
            engine_hysteresis=self.engine_hysteresis,
            single_burn=self.single_burn,
            guidance=self.guidance,
            reward=self.reward,
            waves=replace(WavesConfig(), curriculum=self.waves.curriculum),
            wind=replace(WindConfig(), curriculum=self.wind.curriculum),
        )

    def with_overrides(self, assignments: list[str]) -> "EnvConfig":
        """`["gamma=0.995", "fuel.mass=80"]` → nouveau config, pour les ablations en ligne de
        commande. Un nom sans groupe est cherché dans tous les groupes (les noms y sont uniques)."""
        config = self
        for item in assignments:
            key, _, value = item.partition("=")
            group, name = _resolve(key)
            target = getattr(config, group) if group else config
            current = getattr(target, name)
            updated = replace(target, **{name: _parse(key, value, current)})
            config = replace(config, **{group: updated}) if group else updated
        return config


# Groupes de réglages (start, barge, fuel…) → leurs champs
GROUP_FIELDS = {f.name: {g.name for g in fields(f.type)} for f in fields(EnvConfig) if is_dataclass(f.type)}


def _resolve(key: str) -> tuple[str | None, str]:
    """Nom d'un réglage (« fuel.mass », « w_fuel », « heading_frame ») → (groupe ou None, champ)."""
    group, _, name = key.rpartition(".")
    if group:
        if name in GROUP_FIELDS.get(group, ()):
            return group, name
    elif name in {f.name for f in fields(EnvConfig)} and name not in GROUP_FIELDS:
        return None, name
    else:
        matches = [g for g, names in GROUP_FIELDS.items() if name in names]
        if len(matches) == 1:
            return matches[0], name
    raise KeyError(f"paramètre inconnu : {key}")


def _parse(key: str, value: str, current):
    if isinstance(current, tuple):
        values = tuple(float(v) for v in value.split(","))
        if len(values) != len(current):
            raise ValueError(f"{key} attend {len(current)} valeurs séparées par des virgules")
        return values
    if isinstance(current, bool):
        if value.lower() not in {"true", "false", "1", "0"}:
            raise ValueError(f"{key} attend true ou false")
        return value.lower() in {"true", "1"}
    return type(current)(value)


def add_config_args(parser: argparse.ArgumentParser) -> None:
    """Options communes aux scripts : phase du contrat et modifications de EnvConfig."""
    parser.add_argument("--phase", type=int, default=0)
    parser.add_argument("--set", nargs="+", default=[], metavar="CHAMP=VALEUR", help="modifie EnvConfig")


def config_from_args(args: argparse.Namespace) -> EnvConfig:
    return EnvConfig(phase=args.phase).with_overrides(args.set)
