"""PD à un seul allumage, comme le landing burn d'un vrai booster (phase 2 et au-delà).

1. Moteur éteint tant que c'est possible : la fusée tombe librement.
2. Allumage au plus tard, quand l'une de deux limites est atteinte :
   - vertical : freiner jusqu'au pont demande `ignition_throttle` de la poussée maximale ;
   - horizontal : le brûlage restant est juste assez long pour rejoindre l'aplomb du pont, mais pas
     avant que le freinage vertical demande la poussée minimale (sinon la fusée s'arrêterait
     au-dessus du pont et devrait rallumer).
3. Pendant le brûlage, la décélération constante qui amène la fusée au pont à `touchdown_speed`
   est recalculée à chaque décision (guidage en boucle fermée) : la poussée reste entre la poussée
   minimale et le maximum, sans rallumage.
4. Horizontal : vitesse visée vers l'aplomb du pont, bornée par une courbe de freinage √(a·d),
   annulée près du pont (toucher sans glisser plutôt qu'au centre).

Freiner tard et fort minimise les pertes dues à la gravité, donc le carburant consommé.
"""

from dataclasses import dataclass

import numpy as np

from rocket_mathis.control.base import AttitudeSettings, Controller
from rocket_mathis.env.config import EnvConfig
from rocket_mathis.sim.engine import T_MAX, G


@dataclass(frozen=True)
class BurnSettings:
    ignition_throttle: float = 0.8  # fraction de T_max demandée au moment d'allumer
    touchdown_speed: float = 0.8  # m/s, vitesse verticale visée au contact
    lateral_accel: float = 3.0  # m/s², accélération horizontale maximale pendant le brûlage
    attitude_delay: float = 3.0  # s, marge pour réorienter la fusée après l'allumage
    fade_height: float = 10.0  # m, l'accélération horizontale diminue sous cette hauteur
    # m, sous cette hauteur la vitesse horizontale visée tend vers 0 (0 = jamais). Choisi sur les
    # graines 20 000 à 20 199 : optimum net à 30-35 m (étape 10).
    settle_height: float = 35.0
    # Allumage latéral : la poussée minimale ne freine pas trop si l'excédent part sur le côté. On
    # compte donc la poussée d'une accélération latérale de `lateral_accel` en plus du freinage
    # vertical. Compter le seul freinage vertical faisait allumer trop tard les départs bas et très
    # décalés : la fusée finissait à l'eau, à côté du pont, avec 15 kg de carburant (False : ancien
    # critère). Phase 2 : 96 → 99 % sur les graines du contrat (étape 12).
    lateral_thrust_budget: bool = True


class SingleBurnController(Controller):
    def __init__(
        self,
        config: EnvConfig | None = None,
        settings: BurnSettings | None = None,
        attitude: AttitudeSettings | None = None,
    ):
        super().__init__(config, attitude)
        self.settings = settings or BurnSettings()
        self._lit = False
        self._touched = False

    def new_episode(self) -> None:
        self._lit = self._touched = False

    def act(self, o: dict, mass: float) -> np.ndarray:
        self._touched |= bool(o["feet"].any())
        if self._touched:  # posée, même si elle rebondit : moteur coupé pour de bon
            return self.off()
        height, speed = max(o["position"][2], 0.1), -o["velocity"][2]
        az = self.braking(height, speed)
        a_xy = self.horizontal_accel(o)
        f = np.array([a_xy[0], a_xy[1], G + az])
        self._lit = self.engine_on(o, mass, height, speed, az)
        minimum = self.config.fuel.min_throttle * T_MAX if self.config.has_fuel else 0.0
        thrust = float(np.clip(mass * f @ o["z_axis"], minimum, T_MAX)) if self._lit else 0.0
        return self.command(o, f, thrust, mass)

    def braking(self, height: float, speed: float) -> float:
        """Décélération constante qui amène au pont à la vitesse de contact."""
        return max(speed**2 - self.settings.touchdown_speed**2, 0.0) / (2 * height)

    def engine_on(self, o: dict, mass: float, height: float, speed: float, az: float) -> bool:
        """Allumer au plus tard (vertical ou horizontal), puis rester allumé jusqu'au contact."""
        s, c = self.settings, self.config
        if self._lit:
            return not (speed < 0 and height > 1.0)  # la fusée remonte : on coupe, quitte à rallumer
        burn_time = 2 * height / max(speed + s.touchdown_speed, 1.0)
        throttle = mass * (G + az) / T_MAX  # poussée demandée par le seul freinage vertical
        vertical = throttle >= s.ignition_throttle
        # allumer plus tôt ne sert à rien : la poussée minimale freinerait trop et la fusée
        # s'arrêterait au-dessus du pont
        if s.lateral_thrust_budget:  # l'excédent de poussée minimale part sur le côté
            throttle = mass * np.hypot(G + az, s.lateral_accel) / T_MAX
        lateral = (
            burn_time <= self.lateral_time(o["position"][:2], o["velocity"][:2])
            and throttle >= c.fuel.min_throttle + 0.02
        )
        return vertical or lateral

    def horizontal_accel(self, o: dict) -> np.ndarray:
        """Rejoindre en ~1 s la vitesse horizontale visée, adouci près du pont."""
        s, dp, dv = self.settings, o["position"], o["velocity"]
        v_xy = self.lateral_velocity(dp[:2])
        if s.settle_height > 0:  # près du pont : toucher sans vitesse latérale plutôt qu'au centre
            v_xy *= np.clip(dp[2] / s.settle_height, 0.0, 1.0)
        a_xy = 1.2 * (v_xy - dv[:2])
        max_accel = s.lateral_accel * np.clip(dp[2] / s.fade_height, 0.2, 1.0)
        norm = np.linalg.norm(a_xy)
        if norm > max_accel:
            a_xy *= max_accel / norm
        return a_xy

    def lateral_velocity(self, r: np.ndarray) -> np.ndarray:
        """Vitesse horizontale visée : vers l'aplomb du pont, en pouvant freiner à mi-accélération."""
        distance = np.linalg.norm(r)
        if distance < 1e-6:
            return np.zeros(2)
        speed = min(np.sqrt(self.settings.lateral_accel * distance), 0.6 * distance)
        return -r / distance * speed

    def lateral_time(self, r: np.ndarray, v: np.ndarray) -> float:
        """Durée approchée pour rejoindre l'aplomb du pont et s'y arrêter."""
        a = self.settings.lateral_accel
        return (
            2 * np.sqrt(np.linalg.norm(r) / (0.5 * a)) + np.linalg.norm(v) / a + self.settings.attitude_delay
        )
