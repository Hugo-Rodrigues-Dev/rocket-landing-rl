"""Observation v1 (étapes 6 à 15) : gardée pour rejouer les modèles entraînés avec elle.

26 valeurs, 27 avec le carburant, 32 avec les vagues ; « v1-freinage » ajoute le freinage
(35 valeurs dans toutes les phases, les valeurs absentes à 0). Vecteurs dans le repère de cap.
    [0:3]   position du bas des pieds par rapport au centre du pont      ÷ 100 m
    [3:6]   vitesse de ce point par rapport au pont                       ÷ 20 m/s
    [6:9]   axe x de la fusée
    [9:12]  axe z de la fusée
    [12:15] vitesse angulaire, repère de la fusée                         ÷ 2 rad/s
    [15:17] vitesse horizontale de la barge                               ÷ 3 m/s
    [17:21] contact de chaque pied avec le pont (0 / 1)
    [21:24] écart de la vitesse [3:6] à la vitesse de référence v_ref     ÷ 10 m/s
    [24]    altitude en échelle log
    [25]    temps restant (1 → 0)
    [26]    carburant restant (1 → 0), phase 2
    [27:29] inclinaison du pont ÷ 0,05 ; [29] sa vitesse verticale ÷ 0,5 m/s ;
    [30:32] sa vitesse angulaire ÷ 0,05 rad/s (phase 3)
    [32:35] freinage (v1-freinage) : décélération pour s'arrêter au pont ÷ 10 m/s², poussée
            correspondante (fraction de T_MAX), marge pour rattraper l'écart latéral ÷ 10 s
"""

import math

import numpy as np

from rocket_mathis.env.observation.layout import Layout
from rocket_mathis.env.state import State
from rocket_mathis.sim.engine import T_MAX, G

DRY_MASS = 1000.0  # kg, masse à vide (contrat)
LOG_ALTITUDE_SCALE = math.log1p(100.0)
TOUCHDOWN_SPEED = 0.8  # m/s, vitesse verticale visée au contact (comme le PD)
LATERAL_ACCEL = 3.0  # m/s², accélération horizontale de référence pour rattraper l'écart
ATTITUDE_DELAY = 3.0  # s, marge pour orienter la fusée

FIELDS = {
    "position": (slice(0, 3), 100.0),
    "velocity": (slice(3, 6), 20.0),
    "x_axis": (slice(6, 9), 1.0),
    "z_axis": (slice(9, 12), 1.0),
    "angular_velocity": (slice(12, 15), 2.0),
    "barge_velocity": (slice(15, 17), 3.0),
    "feet": (slice(17, 21), 1.0),
    "velocity_error": (slice(21, 24), 10.0),
    "log_altitude": (slice(24, 25), 1.0),
    "time_left": (slice(25, 26), 1.0),
    "fuel": (slice(26, 27), 1.0),
    "deck_tilt": (slice(27, 29), 0.05),
    "deck_heave_velocity": (slice(29, 30), 0.5),
    "deck_angular_velocity": (slice(30, 32), 0.05),
    "braking": (slice(32, 35), 1.0),
}
GROUPS = {
    "guidage": ("position", "velocity", "velocity_error", "log_altitude", "braking"),
    "attitude": ("x_axis", "z_axis", "angular_velocity"),
    "contexte": (
        "barge_velocity",
        "feet",
        "time_left",
        "fuel",
        "deck_tilt",
        "deck_heave_velocity",
        "deck_angular_velocity",
    ),
}


def heading_rotation(rot: np.ndarray) -> np.ndarray:
    """Rotation autour de la verticale qui amène l'axe x de la fusée dans le plan (x, z)."""
    heading = math.atan2(rot[1, 0], rot[0, 0])
    c, sn = math.cos(heading), math.sin(heading)
    return np.array([[c, sn, 0.0], [-sn, c, 0.0], [0.0, 0.0, 1.0]])


def braking_features(s: State) -> np.ndarray:
    """Décélération pour s'arrêter au pont, poussée qu'elle demande, marge latérale (v1-freinage)."""
    height, speed = max(s.rel_pos[2], 0.1), -s.rel_vel[2]
    decel = max(speed**2 - TOUCHDOWN_SPEED**2, 0.0) / (2 * height)
    throttle = (DRY_MASS + s.fuel) * (G + decel) / T_MAX
    burn_time = 2 * height / max(speed + TOUCHDOWN_SPEED, 1.0)
    distance, drift = math.hypot(*s.rel_pos[:2]), math.hypot(*s.rel_vel[:2])
    lateral_time = 2 * math.sqrt(distance / (0.5 * LATERAL_ACCEL)) + drift / LATERAL_ACCEL + ATTITUDE_DELAY
    return np.array(
        [min(decel, 30.0) / 10, min(throttle, 3.0), np.clip((lateral_time - burn_time) / 10, -3, 3)]
    )


def _raw(config, s: State, braking: bool = False) -> np.ndarray:
    rot = s.rocket_rotation
    vectors = np.stack(
        [s.rel_pos, s.rel_vel, rot[:, 0], rot[:, 2], s.rel_vel - s.v_ref, s.deck_normal, s.deck_omega]
    )
    barge_vel = s.barge_velocity
    if config.heading_frame:
        to_heading = heading_rotation(rot)
        vectors = vectors @ to_heading.T
        barge_vel = to_heading[:2, :2] @ barge_vel
    rel_pos, rel_vel, x_axis, z_axis, velocity_error, deck_normal, deck_omega = vectors
    altitude = s.rel_pos[2]
    obs = np.concatenate(
        [
            rel_pos,
            rel_vel,
            x_axis,
            z_axis,
            s.angular_velocity,
            barge_vel,
            s.feet,
            velocity_error,
            (math.copysign(math.log1p(abs(altitude)), altitude) / LOG_ALTITUDE_SCALE,),
            (s.time_left,),
            (s.fuel / config.fuel.mass,) if config.has_fuel else (),
            *((deck_normal[:2], (s.deck_heave_velocity,), deck_omega[:2]) if config.has_waves else ()),
        ]
    )
    if braking:  # valeurs absentes de la phase à 0, puis le freinage en [32:35]
        obs = np.concatenate([obs, np.zeros(32 - len(obs)), braking_features(s)])
    return obs


LAYOUT = Layout(
    name="v1",
    fields={name: value for name, value in FIELDS.items() if name != "braking"},
    groups={name: tuple(f for f in group if f != "braking") for name, group in GROUPS.items()},
    sizes=(26, 27, 32),
    size_for=lambda c: 32 if c.has_waves else 27 if c.has_fuel else 26,
    raw=_raw,
)
BRAKING = Layout(
    name="v1-freinage",
    fields=FIELDS,
    groups=GROUPS,
    sizes=(35,),
    size_for=lambda c: 35,
    raw=lambda c, s: _raw(c, s, braking=True),
)
