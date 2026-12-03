"""Observation et action : une disposition par version de l'observation (EnvConfig.observation).

    v2           (par défaut, étape 16) : vol, propulsion, pont ; voir v2.py
    v1           (étapes 6 à 15) : pour rejouer les modèles entraînés avec elle
    v1-freinage  (campagne « concepts ») : idem, avec le freinage

Les tailles d'observation des versions sont toutes différentes : la taille d'un modèle enregistré
désigne sa version (layout_of_size), et donc l'observation avec laquelle le rejouer.

Action (3 valeurs dans [-1, 1], 6 avec les RCS) :
    [0]   poussée     phases 0 et 1 : -1 → 0, +1 → T_MAX
                      phase 2 : < 0 → moteur éteint, 0 → 60 %, +1 → 100 % de T_MAX
    [1:3] tuyère      ± GIMBAL_MAX autour des axes x et y de la fusée
    [3:6] RCS         couples autour des axes x, y et z de la fusée, ± rcs_torque (phase 2)
"""

import numpy as np

from rocket_mathis.env.observation import v1, v2
from rocket_mathis.env.observation.layout import Layout

LAYOUTS: dict[str, Layout] = {layout.name: layout for layout in (v2.LAYOUT, v1.LAYOUT, v1.BRAKING)}
_BY_SIZE = {size: layout for layout in LAYOUTS.values() for size in layout.sizes}
assert len(_BY_SIZE) == sum(len(layout.sizes) for layout in LAYOUTS.values()), "tailles ambiguës"


def layout(config) -> Layout:
    """La disposition de l'observation de ce config."""
    if config.observation not in LAYOUTS:
        raise KeyError(f"observation inconnue : {config.observation} (choix : {', '.join(LAYOUTS)})")
    return LAYOUTS[config.observation]


def layout_of_size(n_obs: int) -> Layout:
    """La version d'une observation de n_obs valeurs (celle d'un modèle enregistré)."""
    if n_obs not in _BY_SIZE:
        sizes = ", ".join(f"{name} : {layout.sizes}" for name, layout in LAYOUTS.items())
        raise KeyError(f"aucune observation de {n_obs} valeurs ({sizes})")
    return _BY_SIZE[n_obs]


def obs_size(config) -> int:
    return layout(config).size(config)


def encode(config, state) -> np.ndarray:
    """Mesures d'une décision → observation de la phase, dans la version du config."""
    return layout(config).encode(config, state)


def decode(obs: np.ndarray) -> dict[str, np.ndarray]:
    """Observation → valeurs physiques nommées ; la version se lit à la taille."""
    return layout_of_size(len(obs)).decode(obs)


def action_size(config) -> int:
    """Poussée et tuyère (3), plus les RCS en tangage, lacet et roulis (6) quand ils existent."""
    return 6 if config.has_rcs else 3


__all__ = ["LAYOUTS", "Layout", "action_size", "decode", "encode", "layout", "layout_of_size", "obs_size"]
