"""Contrôleur PD de référence, écrit à la main : la base à battre par le RL.

Il ne lit que l'observation de l'agent, comme le ferait une politique apprise :
1. vitesse verticale visée : celle du champ de référence de la récompense (EnvConfig) ;
2. accélération horizontale visée, PD sur la position et la vitesse par rapport au pont ;
3. d'où la direction de poussée voulue, que l'on obtient en inclinant la fusée ;
4. PD d'attitude : l'erreur d'orientation donne un couple, que la tuyère produit.

Phase 2 (poussée de 60 % au moins quand le moteur tourne) : une poussée voulue plus faible
est obtenue en moyenne par impulsions à 60 % (modulation sigma-delta) ; la masse suit le carburant.
"""

import numpy as np

from rocket_mathis.env.config import EnvConfig
from rocket_mathis.env.observation import decode
from rocket_mathis.sim.engine import GIMBAL_MAX, T_MAX

MASS = 1000.0
INERTIA = 11_632.0  # tangage / lacet (kg·m²), calculé par MuJoCo
LEVER = 3.854  # distance centre de masse → pivot de la tuyère (m)
ROLL_DAMPING = 500.0  # N·m par rad/s de roulis
G = 9.81


class PDController:
    def __init__(
        self,
        config: EnvConfig | None = None,  # loi de descente : celle de la récompense
        vertical_gain=1.5,  # 1/s
        position_gain=0.16,  # 1/s²
        velocity_gain=0.8,  # 1/s
        max_horizontal_accel=2.5,  # m/s², soit environ 14° d'inclinaison
        attitude_freq=2.5,  # rad/s
        attitude_damping=0.9,
        deck_align_height=5.0,  # m, phase 3 : s'aligner sur le pont sous cette hauteur (0 = jamais)
    ):
        self.config = config or EnvConfig()
        self._pulse = 0.0  # accumulateur de la modulation (phase 2)
        self.kv = vertical_gain
        self.kp, self.kd = position_gain, velocity_gain
        self.max_horizontal_accel = max_horizontal_accel
        self.deck_align_height = deck_align_height
        self.att_kp = INERTIA * attitude_freq**2
        self.att_kd = 2 * attitude_damping * attitude_freq * INERTIA

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        o = decode(obs)
        c = self.config
        if o["time_left"][0] >= 1.0:  # premier pas d'un épisode
            self._pulse = 0.0
        mass = MASS + (o["fuel"][0] * c.fuel_mass if c.has_fuel else 0.0)
        dp, dv, z_axis = o["position"], o["velocity"], o["z_axis"]
        if o["feet"].any():  # un pied touche : on coupe, la fusée se pose
            return self._off()

        # 1. vertical : suivre v_ref, plus l'accélération qu'elle demande le long de la descente
        # (anticipation : sans elle, un profil de freinage constant serait suivi avec ~1,7 m/s de retard)
        vz_target = c.reference_velocity(dp)[2]
        slope = (c.reference_velocity(dp + [0.0, 0.0, 0.05])[2] - vz_target) / 0.05  # d(v_ref)/dh
        az = slope * dv[2] + self.kv * (vz_target - dv[2])

        # 2. horizontal, adouci près du pont pour toucher bien droit
        a_xy = -self.kp * dp[:2] - self.kd * dv[:2]
        max_accel = self.max_horizontal_accel * np.clip(dp[2] / 10.0, 0.2, 1.0)
        norm = np.linalg.norm(a_xy)
        if norm > max_accel:
            a_xy *= max_accel / norm

        # 3. poussée voulue (par unité de masse, dans le monde)
        f = np.array([a_xy[0], a_xy[1], max(G + az, 1.0)])
        thrust = float(np.clip(mass * f @ z_axis, 0.0, T_MAX))
        if c.has_fuel:
            thrust = self._modulate(thrust)
        return self._command(o, f, thrust, mass)

    def _command(self, o: dict, f: np.ndarray, thrust: float, mass: float) -> np.ndarray:
        """4. attitude : la tuyère incline la fusée vers la direction de poussée voulue `f`."""
        x_axis, z_axis, omega = o["x_axis"], o["z_axis"], o["angular_velocity"]
        z_target = f / np.linalg.norm(f)
        if "deck_tilt" in o and self.deck_align_height > 0:
            # vagues (phase 3) : dans les derniers mètres, se présenter parallèle au pont incliné,
            # sinon un seul pied touche et la fusée bascule (inclinaison relative au contact)
            tilt = o["deck_tilt"]
            normal = np.array([tilt[0], tilt[1], np.sqrt(max(1.0 - tilt @ tilt, 0.0))])
            w = np.clip(1.0 - o["position"][2] / self.deck_align_height, 0.0, 1.0)
            z_target = (1 - w) * z_target + w * normal
            z_target /= np.linalg.norm(z_target)
        # rotation qui amène l'axe actuel sur l'axe voulu, exprimée dans la fusée
        rotation = np.column_stack([x_axis, np.cross(z_axis, x_axis), z_axis])
        error = rotation.T @ np.cross(z_axis, z_target)
        torque = (self.att_kp * error[:2] - self.att_kd * omega[:2]) * mass / MASS
        action = [self._encode(thrust)]
        if self.config.has_rcs:  # les RCS d'abord (ils marchent moteur éteint), la tuyère complète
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

    def _off(self) -> np.ndarray:
        """Tout coupé (après le contact)."""
        return np.array([-1.0] + [0.0] * (5 if self.config.has_rcs else 2))

    def _modulate(self, thrust: float) -> float:
        """Phase 2 : sous la poussée minimale, impulsions à 60 % dont la moyenne vaut `thrust`."""
        minimum = self.config.min_throttle * T_MAX
        if thrust >= minimum:
            return thrust
        self._pulse += thrust / minimum
        if self._pulse >= 0.5:
            self._pulse -= 1.0
            return minimum
        return 0.0

    def _encode(self, thrust: float) -> float:
        """Poussée (N) → action, selon le codage de l'environnement pour la phase."""
        c = self.config
        if not c.has_fuel:
            return 2 * thrust / T_MAX - 1
        if thrust <= 0.0:
            return -1.0
        return (thrust / T_MAX - c.min_throttle) / (1 - c.min_throttle)
