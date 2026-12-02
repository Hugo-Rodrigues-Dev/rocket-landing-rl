"""PD à impulsions : la référence écrite à la main, la base à battre par le RL.

1. vitesse verticale visée : celle du champ de référence de la récompense (EnvConfig) ;
2. accélération horizontale visée : PD sur la position et la vitesse par rapport au pont ;
3. d'où la direction de poussée voulue, obtenue en inclinant la fusée (Controller.command).

Phase 2 (poussée de 60 % au moins quand le moteur tourne) : une poussée voulue plus faible est
obtenue en moyenne par impulsions à 60 % (modulation sigma-delta) ; la masse suit le carburant.
"""

from dataclasses import dataclass

import numpy as np

from rocket_mathis.control.base import AttitudeSettings, Controller
from rocket_mathis.env.config import EnvConfig
from rocket_mathis.sim.engine import T_MAX, G


@dataclass(frozen=True)
class PDGains:
    vertical: float = 1.5  # 1/s, sur l'écart à la vitesse verticale visée
    position: float = 0.16  # 1/s², sur l'écart horizontal au centre du pont
    velocity: float = 0.8  # 1/s, sur la vitesse horizontale
    max_horizontal_accel: float = 2.5  # m/s², soit environ 14° d'inclinaison


class PDController(Controller):
    def __init__(
        self,
        config: EnvConfig | None = None,
        gains: PDGains | None = None,
        attitude: AttitudeSettings | None = None,
    ):
        super().__init__(config, attitude)
        self.gains = gains or PDGains()
        self._pulse = 0.0  # accumulateur de la modulation (phase 2)

    def new_episode(self) -> None:
        self._pulse = 0.0

    def act(self, o: dict, mass: float) -> np.ndarray:
        if o["feet"].any():  # un pied touche : on coupe, la fusée se pose
            return self.off()
        az = self.vertical_accel(o)
        a_xy = self.horizontal_accel(o)
        f = np.array([a_xy[0], a_xy[1], max(G + az, 1.0)])  # poussée voulue par unité de masse
        thrust = float(np.clip(mass * f @ o["z_axis"], 0.0, T_MAX))
        if self.config.has_fuel:
            thrust = self.modulate(thrust)
        return self.command(o, f, thrust, mass)

    def vertical_accel(self, o: dict) -> float:
        """Suivre v_ref, plus l'accélération qu'elle demande le long de la descente (anticipation :
        sans elle, un profil de freinage constant serait suivi avec ~1,7 m/s de retard)."""
        c, dp, dv = self.config, o["position"], o["velocity"]
        vz_target = c.reference_velocity(dp)[2]
        slope = (c.reference_velocity(dp + [0.0, 0.0, 0.05])[2] - vz_target) / 0.05  # d(v_ref)/dh
        return slope * dv[2] + self.gains.vertical * (vz_target - dv[2])

    def horizontal_accel(self, o: dict) -> np.ndarray:
        """PD vers le centre du pont, adouci près du pont pour toucher bien droit."""
        g, dp, dv = self.gains, o["position"], o["velocity"]
        a_xy = -g.position * dp[:2] - g.velocity * dv[:2]
        max_accel = g.max_horizontal_accel * np.clip(dp[2] / 10.0, 0.2, 1.0)
        norm = np.linalg.norm(a_xy)
        if norm > max_accel:
            a_xy *= max_accel / norm
        return a_xy

    def modulate(self, thrust: float) -> float:
        """Phase 2 : sous la poussée minimale, impulsions à 60 % dont la moyenne vaut `thrust`."""
        minimum = self.config.fuel.min_throttle * T_MAX
        if thrust >= minimum:
            return thrust
        self._pulse += thrust / minimum
        if self._pulse >= 0.5:
            self._pulse -= 1.0
            return minimum
        return 0.0
