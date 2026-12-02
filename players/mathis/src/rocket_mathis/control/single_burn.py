"""PD à un seul allumage, comme le landing burn d'un vrai booster (phase 2 et au-delà)."""

import numpy as np

from rocket_mathis.control.pd import MASS, G, PDController
from rocket_mathis.env.config import EnvConfig
from rocket_mathis.env.observation import decode
from rocket_mathis.sim.engine import T_MAX


class SingleBurnController(PDController):
    """Un seul allumage, comme le landing burn d'un vrai booster (phase 2 et au-delà).

    1. Moteur éteint tant que c'est possible : la fusée tombe librement.
    2. Allumage au plus tard, quand l'une de deux limites est atteinte :
       - vertical : freiner jusqu'au pont demande `ignition_throttle` de la poussée maximale ;
       - horizontal : le brûlage restant juste assez long pour rejoindre l'aplomb du pont, mais
         pas avant que le freinage vertical demande la poussée minimale (sinon la fusée
         s'arrêterait au-dessus du pont et devrait rallumer).
    3. Pendant le brûlage, la décélération constante qui amène la fusée au pont à `touchdown_speed`
       est recalculée à chaque décision (guidage en boucle fermée) : la poussée reste entre la
       poussée minimale et le maximum, sans rallumage.
    4. Horizontal : vitesse visée vers l'aplomb du pont, bornée par une courbe de freinage √(2·a·d),
       pour arriver à l'aplomb sans dépasser.

    Freiner tard et fort minimise les pertes dues à la gravité, donc le carburant consommé.
    La limite est l'horizontal : seul le moteur déplace la fusée sur le côté, et sans RCS elle
    allume avec l'inclinaison prise en chute libre. Les échecs restants sont des écarts
    horizontaux pas rattrapés à temps, qui font basculer la fusée au contact.
    """

    def __init__(
        self,
        config: EnvConfig | None = None,
        ignition_throttle=0.8,  # fraction de T_max demandée au moment d'allumer
        touchdown_speed=0.8,  # m/s, vitesse verticale visée au contact
        lateral_accel=3.0,  # m/s², accélération horizontale maximale pendant le brûlage
        attitude_delay=3.0,  # s, marge pour réorienter la fusée après l'allumage
        fade_height=10.0,  # m, l'accélération horizontale diminue sous cette hauteur
        settle_height=35.0,  # m, sous cette hauteur la vitesse horizontale visée tend vers 0 (0 = jamais)
        **gains,
    ):
        super().__init__(config, **gains)
        self.ignition_throttle = ignition_throttle
        self.touchdown_speed = touchdown_speed
        self.lateral_accel = lateral_accel
        self.attitude_delay = attitude_delay
        self.fade_height = fade_height
        self.settle_height = settle_height
        self._lit = False
        self._touched = False

    def lateral_velocity(self, r: np.ndarray) -> np.ndarray:
        """Vitesse horizontale visée : vers l'aplomb du pont, en pouvant freiner à mi-accélération."""
        distance = np.linalg.norm(r)
        if distance < 1e-6:
            return np.zeros(2)
        speed = min(np.sqrt(self.lateral_accel * distance), 0.6 * distance)
        return -r / distance * speed

    def lateral_time(self, r: np.ndarray, v: np.ndarray) -> float:
        """Durée approchée pour rejoindre l'aplomb du pont et s'y arrêter."""
        a = self.lateral_accel
        return 2 * np.sqrt(np.linalg.norm(r) / (0.5 * a)) + np.linalg.norm(v) / a + self.attitude_delay

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        o = decode(obs)
        c = self.config
        if o["time_left"][0] >= 1.0:
            self._lit = self._touched = False
        mass = MASS + (o["fuel"][0] * c.fuel_mass if c.has_fuel else 0.0)
        dp, dv, z_axis = o["position"], o["velocity"], o["z_axis"]
        self._touched |= bool(o["feet"].any())
        if self._touched:  # posée, même si elle rebondit : moteur coupé pour de bon
            return self._off()

        # décélération constante qui amène au pont à la vitesse de contact
        height = max(dp[2], 0.1)
        speed = -dv[2]
        az = max(speed**2 - self.touchdown_speed**2, 0.0) / (2 * height)

        # horizontal, adouci près du pont pour toucher bien droit
        v_xy = self.lateral_velocity(dp[:2])
        if self.settle_height > 0:  # près du pont : toucher sans vitesse latérale plutôt qu'au centre
            v_xy *= np.clip(dp[2] / self.settle_height, 0.0, 1.0)
        a_xy = 1.2 * (v_xy - dv[:2])  # rejoindre la vitesse visée en ~1 s
        max_accel = self.lateral_accel * np.clip(dp[2] / self.fade_height, 0.2, 1.0)
        norm = np.linalg.norm(a_xy)
        if norm > max_accel:
            a_xy *= max_accel / norm
        f = np.array([a_xy[0], a_xy[1], G + az])

        if not self._lit:
            burn_time = 2 * height / max(speed + self.touchdown_speed, 1.0)
            throttle = mass * (G + az) / T_MAX  # poussée demandée par le seul freinage vertical
            vertical = throttle >= self.ignition_throttle
            # allumer plus tôt ne sert à rien : la poussée minimale freinerait trop et la fusée
            # s'arrêterait au-dessus du pont
            lateral = burn_time <= self.lateral_time(dp[:2], dv[:2]) and throttle >= c.min_throttle + 0.02
            self._lit = vertical or lateral
        elif speed < 0 and height > 1.0:  # la fusée remonte : on coupe, quitte à rallumer
            self._lit = False
        if not self._lit:
            return self._command(o, f, 0.0, mass)
        minimum = c.min_throttle * T_MAX if c.has_fuel else 0.0
        thrust = float(np.clip(mass * f @ z_axis, minimum, T_MAX))
        return self._command(o, f, thrust, mass)
