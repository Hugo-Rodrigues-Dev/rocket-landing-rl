"""Ce qu'est une disposition d'observation : des champs nommés, leurs groupes pour le réseau, et
le passage mesures → observation → valeurs physiques.

Une version de l'observation (v1, v2…) est une `Layout`. L'environnement encode avec celle de son
EnvConfig ; un modèle enregistré est rejoué avec celle qu'il a apprise. Ajouter une version revient
à écrire un module qui définit sa `Layout` et à l'enregistrer dans `observation/__init__.py`.
"""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

Fields = dict[str, tuple[slice, float]]  # nom → (tranche, échelle)


@dataclass(frozen=True)
class Layout:
    name: str
    fields: Fields
    # groupes de champs, un encodeur chacun dans le réseau `grouped` ; dans chaque groupe, les champs
    # des phases suivantes viennent en dernier (transfert d'une phase à l'autre)
    groups: dict[str, tuple[str, ...]]
    sizes: tuple[int, ...]  # tailles possibles (une par jeu de phases) : elles désignent la version
    size_for: Callable  # EnvConfig → taille de l'observation de cette phase
    raw: Callable  # (EnvConfig, State) → valeurs avant mise à l'échelle
    # valeurs physiques communes à toutes les versions, calculées depuis les champs décodés
    # (position, x_axis… ; ce que lisent les PD et la visualisation)
    physical: Callable[[dict], dict] = lambda values: values

    def size(self, config) -> int:
        return self.size_for(config)

    def scales(self, n: int) -> np.ndarray:
        scales = np.ones(max(self.sizes))
        for sl, scale in self.fields.values():
            scales[sl] = scale
        return scales[:n]

    def encode(self, config, state) -> np.ndarray:
        """Mesures d'une décision → observation (float32, mise à l'échelle)."""
        raw = self.raw(config, state)
        return (raw / self.scales(len(raw))).astype(np.float32)

    def decode(self, obs: np.ndarray) -> dict[str, np.ndarray]:
        """Observation (complète ou tronquée aux premières valeurs) → valeurs physiques nommées."""
        values = {name: obs[sl] * scale for name, (sl, scale) in self.fields.items() if sl.stop <= len(obs)}
        return self.physical(values)

    def indices(self, group: tuple[str, ...], n_obs: int) -> list[int]:
        """Indices de l'observation couverts par un groupe, parmi les n_obs premières valeurs."""
        return [
            i
            for name in group
            for i in range(self.fields[name][0].start, self.fields[name][0].stop)
            if i < n_obs
        ]
