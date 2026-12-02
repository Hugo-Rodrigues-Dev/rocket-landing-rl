"""Observation et action : disposition, tailles par phase, encodage et décodage.

Observation (26 valeurs, 27 avec le carburant, 32 avec les vagues ; float32). Les vecteurs sont
dans le repère de cap : le repère du monde tourné autour de la verticale pour suivre l'axe x de la
fusée (EnvConfig.heading_frame). L'observation d'une phase prolonge celle de la précédente : un
modèle d'une phase antérieure en lit les premières valeurs.
    [0:3]   position du bas des pieds par rapport au centre du pont      ÷ 100 m
    [3:6]   vitesse de ce point par rapport au pont                       ÷ 20 m/s
    [6:9]   axe x de la fusée (colonne de la matrice de rotation)
    [9:12]  axe z de la fusée (son axe : (0, 0, 1) = droite)
    [12:15] vitesse angulaire, repère de la fusée                         ÷ 2 rad/s
    [15:17] vitesse horizontale de la barge                               ÷ 3 m/s
    [17:21] contact de chaque pied avec le pont (0 / 1)
    [21:24] écart de la vitesse [3:6] à la vitesse de référence v_ref     ÷ 10 m/s
    [24]    altitude en échelle log : lisible au mètre près, à 1 m comme à 100 m
    [25]    temps restant (1 → 0) : le temps écoulé est un échec, l'agent doit le voir
    [26]    carburant restant (1 → 0), à partir de la phase 2 seulement
    [27:29] inclinaison du pont : composantes horizontales de sa normale ÷ 0,05 (phase 3)
    [29]    vitesse verticale du pont                                     ÷ 0,5 m/s (phase 3)
    [30:32] vitesse angulaire du pont, composantes horizontales           ÷ 0,05 rad/s (phase 3)
    [32:35] freinage (option obs_braking ; les valeurs absentes de la phase avant 32 valent 0) :
            décélération pour s'arrêter au pont ÷ 10 m/s², poussée correspondante (fraction de
            T_MAX), marge de temps pour rattraper l'écart latéral ÷ 10 s

Action (3 valeurs dans [-1, 1], 6 avec les RCS) :
    [0]   poussée     phases 0 et 1 : -1 → 0, +1 → T_MAX
                      phase 2 : < 0 → moteur éteint, 0 → 60 %, +1 → 100 % de T_MAX
    [1:3] tuyère      ± GIMBAL_MAX autour des axes x et y de la fusée
    [3:6] RCS         couples autour des axes x, y et z de la fusée, ± rcs_torque (phase 2)
"""

import math

import numpy as np

from rocket_mathis.env.config import EnvConfig
from rocket_mathis.env.state import State
from rocket_mathis.sim.engine import T_MAX, G

DRY_MASS = 1000.0  # kg, masse à vide (contrat)

# Disposition de l'observation : nom → (tranche, échelle). `decode` rend les unités physiques.
OBS_LAYOUT = {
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
    "fuel": (slice(26, 27), 1.0),  # phase 2 et au-delà
    "deck_tilt": (slice(27, 29), 0.05),  # phase 3 et au-delà : ce qu'un capteur du pont mesure
    "deck_heave_velocity": (slice(29, 30), 0.5),
    "deck_angular_velocity": (slice(30, 32), 0.05),
    "braking": (slice(32, 35), 1.0),  # option obs_braking : déjà à l'échelle (braking_features)
}
OBS_SCALES = np.ones(35)
for _slice, _scale in OBS_LAYOUT.values():
    OBS_SCALES[_slice] = _scale
LOG_ALTITUDE_SCALE = math.log1p(100.0)


def obs_size(config: EnvConfig) -> int:
    """26 valeurs, 27 avec le carburant (phase 2), 32 avec les vagues (phase 3) : les modèles des
    phases précédentes gardent leur taille d'observation. 35 avec les observations du freinage."""
    if config.obs_braking:
        return 35
    return 32 if config.has_waves else 27 if config.has_fuel else 26


TOUCHDOWN_SPEED = 0.8  # m/s, vitesse verticale visée au contact (comme le PD)
LATERAL_ACCEL = 3.0  # m/s², accélération horizontale de référence pour rattraper l'écart
ATTITUDE_DELAY = 3.0  # s, marge pour orienter la fusée


def braking_features(config: EnvConfig, s: State) -> np.ndarray:
    """Ce qui décide de l'allumage du PD, donné à l'agent comme mesure (pas comme consigne) :
    décélération constante qui amène au pont à la vitesse de contact, poussée qu'elle demande
    (fraction de T_MAX, masse actuelle), et marge entre le temps pour rattraper l'écart latéral
    et la durée du brûlage restant (> 0 : il est temps d'allumer pour l'horizontal)."""
    height, speed = max(s.rel_pos[2], 0.1), -s.rel_vel[2]
    decel = max(speed**2 - TOUCHDOWN_SPEED**2, 0.0) / (2 * height)
    throttle = (DRY_MASS + s.fuel) * (G + decel) / T_MAX
    burn_time = 2 * height / max(speed + TOUCHDOWN_SPEED, 1.0)
    distance, drift = math.hypot(*s.rel_pos[:2]), math.hypot(*s.rel_vel[:2])
    lateral_time = 2 * math.sqrt(distance / (0.5 * LATERAL_ACCEL)) + drift / LATERAL_ACCEL + ATTITUDE_DELAY
    return np.array(
        [min(decel, 30.0) / 10, min(throttle, 3.0), np.clip((lateral_time - burn_time) / 10, -3, 3)]
    )


def action_size(config: EnvConfig) -> int:
    """Poussée et tuyère (3), plus les RCS en tangage, lacet et roulis (6) quand ils existent."""
    return 6 if config.has_rcs else 3


def decode(obs: np.ndarray) -> dict[str, np.ndarray]:
    """Observation → valeurs physiques nommées (m, m/s, rad/s…)."""
    return {name: obs[sl] * scale for name, (sl, scale) in OBS_LAYOUT.items() if sl.stop <= len(obs)}


def encode(config: EnvConfig, s: State) -> np.ndarray:
    """Mesures de la décision → observation de la phase (float32, mise à l'échelle)."""
    rot = s.rocket_rotation
    vectors = np.stack(
        [s.rel_pos, s.rel_vel, rot[:, 0], rot[:, 2], s.rel_vel - s.v_ref, s.deck_normal, s.deck_omega]
    )
    barge_vel = s.barge_velocity
    if config.heading_frame:
        # rotation autour de la verticale qui amène l'axe x de la fusée dans le plan (x, z)
        heading = math.atan2(rot[1, 0], rot[0, 0])
        c, sn = math.cos(heading), math.sin(heading)
        to_heading = np.array([[c, sn, 0.0], [-sn, c, 0.0], [0.0, 0.0, 1.0]])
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
    if config.obs_braking:  # valeurs absentes de la phase à 0, puis le freinage en [32:35]
        obs = np.concatenate([obs, np.zeros(32 - len(obs)), braking_features(config, s)])
    return (obs / OBS_SCALES[: len(obs)]).astype(np.float32)
