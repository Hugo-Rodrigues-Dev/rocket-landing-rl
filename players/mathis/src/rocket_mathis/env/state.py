"""Les mesures d'une décision, calculées une fois et partagées par l'observation, la récompense et
les fins d'épisode."""

from dataclasses import dataclass, field

import numpy as np


@dataclass
class State:
    rel_pos: np.ndarray  # bas des pieds − centre du pont (m)
    rel_vel: np.ndarray  # vitesse de ce point par rapport au pont (m/s)
    v_ref: np.ndarray  # vitesse de référence en ce point (m/s)
    feet: np.ndarray  # pieds posés sur le pont [4]
    tilt: float  # inclinaison de la fusée (rad)
    angular_velocity: np.ndarray  # vitesse angulaire, repère de la fusée (rad/s)
    rocket_rotation: np.ndarray  # matrice de rotation de la fusée (3 × 3)
    barge_velocity: np.ndarray  # vitesse horizontale commandée de la barge (m/s)
    deck_normal: np.ndarray  # normale du pont, monde
    deck_omega: np.ndarray  # vitesse angulaire du pont, monde (rad/s)
    deck_heave_velocity: float  # vitesse verticale du pont (m/s)
    time_left: float  # 1 → 0
    fuel: float  # kg
    # accélération mesurée par un accéléromètre : accélération moins gravité (m/s², monde) ;
    # 0 en chute libre, la poussée, le vent et le contact sinon
    specific_force: np.ndarray = field(default_factory=lambda: np.zeros(3))
    last_action: np.ndarray = field(default_factory=lambda: np.zeros(6))  # action précédente, 6 valeurs
    engine_on: bool = False
