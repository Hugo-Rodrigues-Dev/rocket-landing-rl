"""Observation v2 (étape 16) : repensée pour un pilote à un seul allumage, sans valeur inutile.

Trois blocs, dans l'ordre des phases : un modèle d'une phase lit les premières valeurs de la
suivante (un modèle de phase 2 se rejoue tel quel en phases 3 et 4). Vecteurs dans le repère de cap
(le monde tourné autour de la verticale pour suivre l'axe x de la fusée).

Vol (toutes les phases, 23 valeurs)
    [0:2]   position horizontale du bas des pieds par rapport au centre du pont   ÷ 30 m
    [2]     altitude au-dessus du pont, en échelle log (1 à 100 m)
    [3:6]   vitesse par rapport au pont                                           ÷ 20 m/s
    [6:9]   axe de la fusée (l'axe x s'en déduit dans le repère de cap)
    [9:12]  vitesse angulaire, repère de la fusée                                  ÷ 2 rad/s
    [12:15] accélération mesurée, comme un accéléromètre (sans la gravité ;
            0 en chute libre) : la poussée réelle, le vent, le contact             ÷ 10 m/s²
    [15:17] allumage : poussée qu'il faudrait pour s'arrêter au pont (fraction de
            T_MAX) ; marge pour rattraper l'écart latéral                         ÷ 10 s
    [17:19] vitesse horizontale de la barge                                        ÷ 3 m/s
    [19]    temps restant (1 → 0)
    [20:23] action précédente : poussée, tuyère
Propulsion (phase 2 et au-delà, + 5 = 28)
    [23]    carburant restant (1 → 0)
    [24]    moteur allumé (0 / 1)
    [25:28] action précédente des RCS
Pont (phase 3 et au-delà, + 5 = 33)
    [28:30] inclinaison du pont : composantes horizontales de sa normale          ÷ 0,05
    [30]    vitesse verticale du pont                                              ÷ 0,5 m/s
    [31:33] vitesse angulaire du pont                                              ÷ 0,05 rad/s

Retiré de v1 : l'axe x (il se déduit de l'axe z dans le repère de cap), les contacts des pieds
(moteur et RCS sont coupés au premier contact, ils ne servent jamais à décider), l'écart à la
vitesse de référence (il se déduit de la position et de la vitesse, et encode le guidage d'un
moteur qui rallume), la position verticale linéaire (doublon de l'altitude).
"""

import math

import numpy as np

from rocket_mathis.env.observation.layout import Layout
from rocket_mathis.env.observation.v1 import DRY_MASS, LOG_ALTITUDE_SCALE, heading_rotation
from rocket_mathis.env.state import State
from rocket_mathis.sim.engine import T_MAX, G

TOUCHDOWN_SPEED = 0.8  # m/s, vitesse verticale visée au contact (comme le PD)
LATERAL_ACCEL = 3.0  # m/s², accélération horizontale du rattrapage latéral (comme le PD)
ATTITUDE_DELAY = 3.0  # s, marge pour orienter la fusée après l'allumage (comme le PD)

FIELDS = {
    "position_xy": (slice(0, 2), 30.0),
    "altitude_log": (slice(2, 3), 1.0),
    "velocity": (slice(3, 6), 20.0),
    "z_axis": (slice(6, 9), 1.0),
    "angular_velocity": (slice(9, 12), 2.0),
    "acceleration": (slice(12, 15), 10.0),
    "ignition": (slice(15, 17), 1.0),  # déjà à l'échelle (ignition_features)
    "barge_velocity": (slice(17, 19), 3.0),
    "time_left": (slice(19, 20), 1.0),
    "last_action": (slice(20, 23), 1.0),
    "fuel": (slice(23, 24), 1.0),
    "engine_on": (slice(24, 25), 1.0),
    "last_rcs": (slice(25, 28), 1.0),
    "deck_tilt": (slice(28, 30), 0.05),
    "deck_heave_velocity": (slice(30, 31), 0.5),
    "deck_angular_velocity": (slice(31, 33), 0.05),
}
# Dans chaque groupe, les champs des phases suivantes en dernier (transfert d'une phase à l'autre).
GROUPS = {
    "guidage": ("position_xy", "altitude_log", "velocity", "ignition"),  # où aller, quand allumer
    "attitude": ("z_axis", "angular_velocity", "acceleration"),  # orientation, rotation, forces
    "commande": ("last_action", "fuel", "engine_on", "last_rcs"),  # état du moteur et des actionneurs
    "contexte": (
        "barge_velocity",
        "time_left",
        "deck_tilt",
        "deck_heave_velocity",
        "deck_angular_velocity",
    ),
}


def ignition_features(s: State) -> np.ndarray:
    """Quand allumer, en deux mesures (ce que calcule le PD à un seul allumage pour décider) :
    - la poussée qu'il faudrait, en fraction de T_MAX, pour s'arrêter au pont à décélération
      constante (le moteur peut donner 60 à 100 %) ;
    - la marge entre la durée de ce freinage et le temps qu'il faut pour rattraper l'écart
      latéral (> 0 : l'écart demande d'allumer plus tôt que le seul freinage vertical)."""
    height, speed = max(s.rel_pos[2], 0.1), -s.rel_vel[2]
    decel = max(speed**2 - TOUCHDOWN_SPEED**2, 0.0) / (2 * height)
    throttle = (DRY_MASS + s.fuel) * (G + decel) / T_MAX
    burn_time = 2 * height / max(speed + TOUCHDOWN_SPEED, 1.0)
    distance, drift = math.hypot(*s.rel_pos[:2]), math.hypot(*s.rel_vel[:2])
    lateral_time = 2 * math.sqrt(distance / (0.5 * LATERAL_ACCEL)) + drift / LATERAL_ACCEL + ATTITUDE_DELAY
    return np.array([min(throttle, 3.0), np.clip((lateral_time - burn_time) / 10, -3.0, 3.0)])


def _raw(config, s: State) -> np.ndarray:
    if not config.heading_frame:
        raise ValueError("l'observation v2 suppose le repère de cap (l'axe x s'y déduit de l'axe z)")
    to_heading = heading_rotation(s.rocket_rotation)
    rel_pos, rel_vel, z_axis, accel, deck_normal, deck_omega = (
        np.stack(
            [s.rel_pos, s.rel_vel, s.rocket_rotation[:, 2], s.specific_force, s.deck_normal, s.deck_omega]
        )
        @ to_heading.T
    )
    altitude = s.rel_pos[2]
    blocks = [
        rel_pos[:2],
        (math.copysign(math.log1p(abs(altitude)), altitude) / LOG_ALTITUDE_SCALE,),
        rel_vel,
        z_axis,
        s.angular_velocity,
        accel,
        ignition_features(s),
        to_heading[:2, :2] @ s.barge_velocity,
        (s.time_left,),
        s.last_action[:3],
    ]
    if config.has_fuel:
        blocks += [(s.fuel / config.fuel.mass,), (float(s.engine_on),), s.last_action[3:6]]
    if config.has_waves:
        blocks += [deck_normal[:2], (s.deck_heave_velocity,), deck_omega[:2]]
    return np.concatenate(blocks)


def _physical(v: dict) -> dict:
    """Les valeurs communes à toutes les versions (PD, visualisation) : position complète et axe x."""
    a = float(v["altitude_log"][0]) * LOG_ALTITUDE_SCALE
    v["position"] = np.array([*v["position_xy"], math.copysign(math.expm1(abs(a)), a)])
    z = v["z_axis"]
    # repère de cap : l'axe x est dans le plan (x, z), orthogonal à l'axe z, composante x ≥ 0
    x = np.array([z[2], 0.0, -z[0]])
    norm = np.linalg.norm(x)
    v["x_axis"] = (x if x[0] >= 0 else -x) / norm if norm > 1e-9 else np.array([1.0, 0.0, 0.0])
    return v


LAYOUT = Layout(
    name="v2",
    fields=FIELDS,
    groups=GROUPS,
    sizes=(23, 28, 33),
    size_for=lambda c: 33 if c.has_waves else 28 if c.has_fuel else 23,
    raw=_raw,
    physical=_physical,
)
