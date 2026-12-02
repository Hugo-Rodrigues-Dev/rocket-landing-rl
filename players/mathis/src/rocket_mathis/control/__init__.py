"""Contrôleurs écrits à la main, sans apprentissage : la référence du contrat v2 (chaque phase doit
être validée par un contrôleur simple) et le guide du jump start.

    base.py         Controller : lecture de l'observation, attitude, RCS et tuyère (commun)
    pd.py           PD à impulsions : suit le champ de vitesse de la récompense
    single_burn.py  PD à un seul allumage, comme le landing burn d'un booster

Les réglages sont des dataclasses figées : SingleBurnController(config, BurnSettings(settle_height=30)).
"""

from rocket_mathis.control.base import AttitudeSettings, Controller
from rocket_mathis.control.pd import PDController, PDGains
from rocket_mathis.control.single_burn import BurnSettings, SingleBurnController

__all__ = [
    "AttitudeSettings",
    "BurnSettings",
    "Controller",
    "PDController",
    "PDGains",
    "SingleBurnController",
]
