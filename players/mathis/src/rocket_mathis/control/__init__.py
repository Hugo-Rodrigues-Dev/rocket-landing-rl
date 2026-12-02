"""Contrôleurs écrits à la main, sans apprentissage : la référence du contrat v2 (chaque phase doit
être validée par un contrôleur simple) et le guide du jump start.

    pd.py           PD à impulsions : suit le champ de vitesse de la récompense
    single_burn.py  PD à un seul allumage, comme le landing burn d'un booster
"""

from rocket_mathis.control.pd import PDController
from rocket_mathis.control.single_burn import SingleBurnController

__all__ = ["PDController", "SingleBurnController"]
