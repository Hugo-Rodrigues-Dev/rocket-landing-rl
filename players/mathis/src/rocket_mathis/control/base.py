"""Ce que partagent les contrôleurs écrits à la main : lire l'observation comme une politique apprise,
et orienter la fusée vers une direction de poussée voulue (attitude, RCS, tuyère)."""

from dataclasses import dataclass

import numpy as np

from rocket_mathis.env.config import EnvConfig
from rocket_mathis.env.observation import decode
from rocket_mathis.sim.engine import GIMBAL_MAX, T_MAX

MASS = 1000.0  # masse à vide (kg)
INERTIA = 11_632.0  # tangage / lacet (kg·m²), calculé par MuJoCo
LEVER = 3.854  # distance centre de masse → pivot de la tuyère (m)
ROLL_DAMPING = 500.0  # N·m par rad/s de roulis
G = 9.81


@dataclass(frozen=True)
class AttitudeSettings:
    frequency: float = 2.5  # rad/s, pulsation propre de la boucle d'attitude
    damping: float = 0.9
    # Phase 3 : sous cette hauteur, viser la normale du pont incliné plutôt que la direction de
    # poussée, sinon un seul pied touche et la fusée bascule (0 = jamais). Plateau de 3 à 8 m.
    deck_align_height: float = 5.0


class Controller:
    """Une politique écrite à la main : observation → action, comme un modèle entraîné.

    Les sous-classes écrivent `act` (la direction et l'intensité de poussée voulues) et, si elles
    gardent un état d'un pas à l'autre, `new_episode`.
    """

    def __init__(self, config: EnvConfig | None = None, attitude: AttitudeSettings | None = None):
        self.config = config or EnvConfig()
        self.attitude = attitude = attitude or AttitudeSettings()
        self._kp = INERTIA * attitude.frequency**2
        self._kd = 2 * attitude.damping * attitude.frequency * INERTIA

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        o = decode(obs)
        if o["time_left"][0] >= 1.0:  # premier pas d'un épisode
            self.new_episode()
        return self.act(o, self.mass(o))

    def new_episode(self) -> None:
        """Remettre à zéro l'état gardé d'un pas à l'autre."""

    def act(self, o: dict, mass: float) -> np.ndarray:
        raise NotImplementedError

    # ------------------------------------------------------------------ outils communs

    def mass(self, o: dict) -> float:
        """Masse actuelle : à vide, plus le carburant restant (phase 2)."""
        c = self.config
        return MASS + (o["fuel"][0] * c.fuel.mass if c.has_fuel else 0.0)

    def off(self) -> np.ndarray:
        """Tout coupé (après le contact)."""
        return np.array([-1.0] + [0.0] * (5 if self.config.has_rcs else 2))

    def target_axis(self, o: dict, f: np.ndarray) -> np.ndarray:
        """Axe voulu pour la fusée : la direction de poussée `f`, puis la normale du pont près du
        contact (phase 3)."""
        z_target = f / np.linalg.norm(f)
        align = self.attitude.deck_align_height
        if "deck_tilt" in o and align > 0:
            tilt = o["deck_tilt"]
            normal = np.array([tilt[0], tilt[1], np.sqrt(max(1.0 - tilt @ tilt, 0.0))])
            w = np.clip(1.0 - o["position"][2] / align, 0.0, 1.0)
            z_target = (1 - w) * z_target + w * normal
            z_target /= np.linalg.norm(z_target)
        return z_target

    def command(self, o: dict, f: np.ndarray, thrust: float, mass: float) -> np.ndarray:
        """Action : poussée `thrust`, et un couple d'attitude qui incline la fusée vers `f`.
        Les RCS donnent le couple d'abord (ils marchent moteur éteint), la tuyère complète."""
        x_axis, z_axis, omega = o["x_axis"], o["z_axis"], o["angular_velocity"]
        z_target = self.target_axis(o, f)
        # rotation qui amène l'axe actuel sur l'axe voulu, exprimée dans la fusée
        rotation = np.column_stack([x_axis, np.cross(z_axis, x_axis), z_axis])
        error = rotation.T @ np.cross(z_axis, z_target)
        torque = (self._kp * error[:2] - self._kd * omega[:2]) * mass / MASS
        action = [self.encode_thrust(thrust)]
        if self.config.has_rcs:
            rcs_max = np.asarray(self.config.rcs_torque)
            rcs = np.clip(torque / rcs_max[:2], -1.0, 1.0)
            torque = torque - rcs * rcs_max[:2]
            roll = np.clip(-ROLL_DAMPING * omega[2] / rcs_max[2], -1.0, 1.0)  # amortir le roulis
        authority = max(thrust, 0.3 * T_MAX) * LEVER  # couple disponible par unité de sin(tuyère)
        gimbal = np.arcsin(np.clip(-torque / authority, -1.0, 1.0))
        action += list(gimbal / GIMBAL_MAX)
        if self.config.has_rcs:
            action += [*rcs, roll]
        return np.clip(np.array(action), -1.0, 1.0)

    def encode_thrust(self, thrust: float) -> float:
        """Poussée (N) → action, selon le codage de l'environnement pour la phase."""
        c = self.config
        if not c.has_fuel:
            return 2 * thrust / T_MAX - 1
        if thrust <= 0.0:
            return -1.0
        return (thrust / T_MAX - c.fuel.min_throttle) / (1 - c.fuel.min_throttle)
