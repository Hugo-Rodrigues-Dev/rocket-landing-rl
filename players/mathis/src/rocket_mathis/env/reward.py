"""Récompense : R = γ·Φ(s') − Φ(s) + R_fin − coût du carburant (voir EnvConfig).

Φ guide à chaque pas vers le champ de vitesse de référence (Ng et al. 1999 : ce guidage ne change
pas la politique optimale). R_fin vaut +100 (+50 au centre) si posée, de −50 à −100 si atterrissage
dur selon la vitesse, −100 pour les autres échecs (temps écoulé compris). En option (phase 3),
des termes de contact près du pont et un bonus au premier contact ; en option aussi, des bonus
d'efficacité si posée (vol court, stabilisation rapide).
"""

import math

import numpy as np

from rocket_mathis.env.config import EnvConfig
from rocket_mathis.env.state import State
from rocket_mathis.sim.scene import DECK_HALF


def contact_penalty(config: EnvConfig, s: State, deck_relative) -> float:
    """Terme de Φ près du pont : de travers, en rotation ou en glissant par rapport au pont.
    `deck_relative()` rend (inclinaison, rotation) par rapport au pont, calculé seulement si utile."""
    r = config.reward
    ramp = min(max(1.0 - s.rel_pos[2] / config.guidance.contact_height, 0.0), 1.0)
    if ramp == 0.0:
        return 0.0
    tilt, omega = deck_relative()
    return ramp * (r.w_deck_tilt * tilt + r.w_deck_omega * omega + r.w_drift * math.hypot(*s.rel_vel[:2]))


def has_contact_terms(config: EnvConfig) -> bool:
    r = config.reward
    return bool(r.w_deck_tilt or r.w_deck_omega or r.w_drift)


def potential(config: EnvConfig, s: State, deck_relative) -> float:
    """Φ(s) : plus l'état est loin du champ de référence et du pont, plus Φ est bas."""
    r = config.reward
    return (
        -(
            r.w_vel * np.linalg.norm(s.rel_vel - s.v_ref)
            + r.w_pos * np.linalg.norm(s.rel_pos)
            + r.w_tilt * s.tilt
            + r.w_omega * np.linalg.norm(s.angular_velocity)
        )
        + r.w_feet * s.feet.sum()
        - (contact_penalty(config, s, deck_relative) if has_contact_terms(config) else 0.0)
    )


def touch_quality(impact: dict) -> float:
    """Qualité du premier contact ∈ [0, 1] : 1 = sans glissement, aligné sur le pont, doux.
    Nulle à 1 m/s de glissement, 5° d'inclinaison relative ou 2 m/s de vitesse verticale."""
    return (
        max(0.0, 1.0 - impact["impact_lateral_speed"] / 1.0)
        * max(0.0, 1.0 - impact["impact_deck_tilt_deg"] / 5.0)
        * max(0.0, 1.0 - abs(impact["impact_speed"]) / 2.0)
    )


def efficiency_bonus(config: EnvConfig, flight_time: float, settle_time: float) -> float:
    """Bonus d'un atterrissage réussi : vol court (départ → premier contact) et stabilisation rapide
    (premier contact → fusée immobile), chacun de 0 à son poids."""
    r = config.reward
    fast, slow = r.quick_time
    quick = min(max((slow - flight_time) / (slow - fast), 0.0), 1.0)
    settle = max(0.0, 1.0 - settle_time / r.settle_time)
    return r.w_quick * quick + r.w_settle * settle


def final_reward(config: EnvConfig, outcome: str | None, s: State, impact: dict) -> float:
    """R_fin : posée (plus un bonus de précision), atterrissage dur (selon la vitesse), autre échec."""
    r = config.reward
    if outcome == "landed":
        distance = math.hypot(*s.rel_pos[:2])
        return r.landed_reward + r.precision_bonus * max(0.0, 1.0 - distance / DECK_HALF)
    if outcome == "hard_landing":
        excess = -impact["impact_speed"] - config.end.hard_landing_speed
        return max(r.failure_reward, r.hard_landing_reward + r.hard_landing_slope * excess)
    if outcome is not None:
        return r.failure_reward
    return 0.0
