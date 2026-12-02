"""La fusée dans la scène : ses identifiants, sa masse (carburant compris) et son rayon de contact."""

import mujoco
import numpy as np

from rocket_mathis.sim.scene import FEET


class Rocket:
    def __init__(self, model: mujoco.MjModel):
        m = model
        self.body = m.body("fusee").id
        self.base = m.site("base").id  # au niveau du bas des pieds : altitude 0 = posée
        self.feet = np.array([m.geom(name).id for name in FEET])
        # géométries de contact de la fusée et de ses jambes (les pieds sont portés par des corps enfants)
        geoms = np.flatnonzero((m.body_rootid[m.geom_bodyid] == self.body) & (m.geom_contype > 0))
        self.hull = np.setdiff1d(geoms, self.feet)  # tout sauf les pieds : les toucher est un crash
        self.foot_of = {int(g): i for i, g in enumerate(self.feet)}  # géométrie → numéro du pied
        self.hull_set = {int(g) for g in self.hull}
        # Rayon de la fusée autour de son origine, géométries de contact comprises : en dessous de
        # cette distance du pont, un contact devient possible.
        rest = mujoco.MjData(m)  # jambes déployées, fusée droite : positions dans son repère
        mujoco.mj_forward(m, rest)
        offsets = rest.geom_xpos[geoms] - rest.xpos[self.body]
        self.reach = float((np.linalg.norm(offsets, axis=1) + m.geom_rbound[geoms]).max())
        self.dry_mass = float(m.body_mass[self.body])
        self.dry_inertia = m.body_inertia[self.body].copy()

    def set_fuel(self, model: mujoco.MjModel, fuel: float) -> None:
        """Masse = à vide + carburant. Simplification : le carburant est réparti comme la masse à vide
        (centre de masse inchangé, inertie proportionnelle à la masse)."""
        mass = self.dry_mass + fuel
        model.body_mass[self.body] = mass
        model.body_inertia[self.body] = self.dry_inertia * (mass / self.dry_mass)

    def tilt_deg(self, data: mujoco.MjData) -> float:
        return float(np.degrees(np.arccos(np.clip(data.xmat[self.body][8], -1.0, 1.0))))
