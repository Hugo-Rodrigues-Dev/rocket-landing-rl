"""Passation irréversible entre le réseau d'approche et le réseau de pose."""

from math import isfinite


# Les mesures brutes expriment la hauteur en centaines de mètres et la vitesse en unités de 20 m/s.
def ready_for_handover(observation, info, height_m):
    return (
        info["impact_vertical_m_s"] is None
        and 0 < float(observation[2]) * 100 <= height_m
        and observation[5] < 0
    )


class RelayPolicy:
    # Les deux politiques fournissent des commandes physiques dans le même espace d'actions.
    def __init__(self, approach, specialist, height_m):
        if not isfinite(height_m) or height_m <= 0:
            raise ValueError("La hauteur de relais doit être positive et finie.")
        self.approach = approach
        self.specialist = specialist
        self.height_m = height_m
        self.reset()

    def reset(self):
        self.handover_time_s = None

    # Le spécialiste conserve la main même si la fusée remonte après le relais.
    def command(self, observation, info):
        if self.handover_time_s is None and ready_for_handover(observation, info, self.height_m):
            self.handover_time_s = info["time_s"]
        policy = self.approach if self.handover_time_s is None else self.specialist
        return policy(observation)
