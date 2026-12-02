"""Fins d'épisode (contrat) : posée, atterrissage dur, crash, à l'eau, hors zone, temps écoulé."""

import math

import numpy as np

from rocket_mathis.env.config import EnvConfig
from rocket_mathis.env.state import State
from rocket_mathis.sim.scene import DECK_HALF

OUTCOMES = ("landed", "hard_landing", "crash", "water", "out_of_bounds", "timeout")


def outcome(
    config: EnvConfig, s: State, events: dict, touched: bool, impact: dict, steps: int, max_steps: int
) -> str | None:
    """Issue de l'épisode après cette décision, ou None s'il continue. `events` : crash et eau vus
    par les contacts pendant la décision."""
    c = config
    if events["crash"]:
        return "crash"
    rel = s.rel_pos
    below_deck = rel[2] < -0.5 and np.abs(rel[:2]).max() > DECK_HALF
    if events["water"] or below_deck:
        return "water"
    if touched and impact["impact_speed"] < -c.end.hard_landing_speed:
        return "hard_landing"
    if (
        s.feet.all()
        and np.linalg.norm(s.rel_vel) < c.end.landed_speed
        and np.linalg.norm(s.angular_velocity) < c.end.landed_angular_speed
    ):
        return "landed"
    if (
        np.linalg.norm(rel[:2]) > c.end.max_distance
        or rel[2] > c.end.max_altitude
        or s.tilt > math.radians(c.end.max_flight_tilt_deg)
    ):
        return "out_of_bounds"
    # Posée juste avant la limite : on laisse 2 s à la fusée pour se stabiliser.
    settle = round(2.0 / c.control_dt) if touched else 0
    if steps >= max_steps + settle:
        return "timeout"
    return None
