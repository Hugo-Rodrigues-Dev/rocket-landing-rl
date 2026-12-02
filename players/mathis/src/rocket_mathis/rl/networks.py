"""Architectures des réseaux, interchangeables à l'entraînement avec `--arch`.

    uv run python -m rocket_mathis.rl.networks   # décrit chaque architecture et compte ses paramètres

- `mlp` : la référence, le MLP de Stable-Baselines3 (2 × 256, tanh pour PPO, ReLU pour SAC/TD3).
- `grouped` : notre réseau. L'observation mélange des grandeurs de natures différentes
  (où est le pont, comment la fusée est orientée, le contexte de l'épisode). Chaque groupe
  passe d'abord dans son propre encodeur, normalisé par LayerNorm, avant d'être fusionné.
  Le réseau apprend ainsi une représentation par groupe au lieu de tout mélanger dès la
  première couche ; la normalisation garde des échelles comparables entre groupes.

Une architecture = des `policy_kwargs` de SB3 : un extracteur de caractéristiques (`features_*`,
partagé par la politique et la valeur pour PPO, un par réseau pour SAC et TD3) puis des têtes
(`net_arch`). Pour en ajouter une, écrire son extracteur et l'enregistrer dans ARCHITECTURES.
"""

import argparse
import copy

import gymnasium as gym
import torch
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from torch import nn

from rocket_mathis.env.observation import OBS_LAYOUT

# Groupes d'observations : chacun a son encodeur. Ils couvrent toute l'observation, une seule fois.
OBS_GROUPS = {
    # où aller, à quelle vitesse ; le freinage (option obs_braking) avec
    "guidage": ("position", "velocity", "velocity_error", "log_altitude", "braking"),
    "attitude": ("x_axis", "z_axis", "angular_velocity"),  # orientation et rotation de la fusée
    # barge, contact, temps, carburant, vagues
    "contexte": (
        "barge_velocity",
        "feet",
        "time_left",
        "fuel",
        "deck_tilt",
        "deck_heave_velocity",
        "deck_angular_velocity",
    ),
}


def group_indices(group: tuple[str, ...], n_obs: int = 27) -> list[int]:
    """Indices de l'observation couverts par un groupe, parmi les n_obs premières valeurs
    (26 en phases 0 et 1, 27 avec le carburant, 32 avec les vagues)."""
    return [
        i for name in group for i in range(OBS_LAYOUT[name][0].start, OBS_LAYOUT[name][0].stop) if i < n_obs
    ]


def _block(n_in: int, n_out: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(n_in, n_out), nn.LayerNorm(n_out), nn.SiLU())


class GroupedEncoder(BaseFeaturesExtractor):
    """Un encodeur par groupe d'observations, puis une couche de fusion.

    observation ─┬─ guidage  (10) → Linear → LayerNorm → SiLU ─┐
                 ├─ attitude  (9) → Linear → LayerNorm → SiLU ─┼─ concat → Linear → LayerNorm → SiLU
                 └─ contexte  (7) → Linear → LayerNorm → SiLU ─┘
    """

    def __init__(self, observation_space: gym.spaces.Box, group_dim: int = 64, features_dim: int = 256):
        super().__init__(observation_space, features_dim)
        self.names = list(OBS_GROUPS)
        n_obs = observation_space.shape[0]  # 26, 27 avec le carburant (phase 2), 32 avec les vagues
        indices = {name: group_indices(fields, n_obs) for name, fields in OBS_GROUPS.items()}
        for name, idx in indices.items():
            self.register_buffer(f"idx_{name}", torch.tensor(idx), persistent=False)
        self.encoders = nn.ModuleDict({name: _block(len(idx), group_dim) for name, idx in indices.items()})
        self.fusion = _block(group_dim * len(OBS_GROUPS), features_dim)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        parts = [
            self.encoders[name](obs.index_select(1, getattr(self, f"idx_{name}"))) for name in self.names
        ]
        return self.fusion(torch.cat(parts, dim=1))


ARCHITECTURES = {
    "mlp": {"net_arch": [256, 256]},
    "grouped": {
        "features_extractor_class": GroupedEncoder,
        "features_extractor_kwargs": {"group_dim": 64, "features_dim": 256},
        "net_arch": [256],  # têtes politique / valeur au-dessus de la fusion
    },
    # Variantes (campagne « concepts ») : un seul changement à la fois par rapport à grouped.
    # Politique et critique séparés : chacun son encodeur, les erreurs du critique ne déforment plus
    # les caractéristiques de la politique (PPO de SB3 partage l'extracteur par défaut).
    "grouped-separe": {
        "features_extractor_class": GroupedEncoder,
        "features_extractor_kwargs": {"group_dim": 64, "features_dim": 256},
        "net_arch": [256],
        "share_features_extractor": False,
    },
    # Plus large et plus profond : encodeurs de 128, fusion de 512, deux couches de tête.
    "grouped-large": {
        "features_extractor_class": GroupedEncoder,
        "features_extractor_kwargs": {"group_dim": 128, "features_dim": 512},
        "net_arch": [256, 256],
    },
    # Les deux à la fois (campagne « combinee ») : réseau large, politique et critique séparés.
    "grouped-large-separe": {
        "features_extractor_class": GroupedEncoder,
        "features_extractor_kwargs": {"group_dim": 128, "features_dim": 512},
        "net_arch": [256, 256],
        "share_features_extractor": False,
    },
}


def policy_kwargs(arch: str) -> dict:
    """Copie des policy_kwargs de l'architecture (SB3 peut modifier le dictionnaire reçu)."""
    if arch not in ARCHITECTURES:
        raise KeyError(f"architecture inconnue : {arch} (choix : {', '.join(ARCHITECTURES)})")
    return copy.deepcopy(ARCHITECTURES[arch])


def transfer_weights(source: nn.Module, target: nn.Module) -> list[str]:
    """Copie les poids d'un modèle d'une phase précédente dans celui d'une phase qui observe plus.

    Les nouvelles observations sont ajoutées à la fin de chaque groupe (et de l'observation pour
    `mlp`) : seule la première couche qui les lit s'élargit. Ses colonnes connues sont copiées, les
    nouvelles mises à 0. Le modèle transféré agit donc exactement comme l'ancien tant qu'il n'a pas
    appris à se servir des nouvelles entrées. Rend les noms des couches élargies.
    """
    old, new = source.state_dict(), target.state_dict()
    widened = []
    for name, value in new.items():
        before = old[name]
        if before.shape == value.shape:
            new[name] = before.clone()
        elif value.dim() == 2 and value.shape[0] == before.shape[0] and value.shape[1] > before.shape[1]:
            new[name] = torch.zeros_like(value)
            new[name][:, : before.shape[1]] = before
            widened.append(name)
        else:
            raise ValueError(f"{name} : {tuple(before.shape)} → {tuple(value.shape)}, transfert impossible")
    target.load_state_dict(new)
    return widened


def count_parameters(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())


def describe(arch: str, algo: str) -> str:
    """Le réseau tel que construit par SB3, et son nombre de paramètres."""
    from stable_baselines3.common.vec_env import DummyVecEnv

    from rocket_mathis.env import RocketLandingEnv
    from rocket_mathis.rl.models import make_model

    model = make_model(algo, DummyVecEnv([RocketLandingEnv]), 0.998, 0, arch, 0.0, "cpu")
    return f"{model.policy}\n→ {count_parameters(model.policy):,} paramètres".replace(",", " ")


def main():
    parser = argparse.ArgumentParser(description="Décrire les architectures de réseau")
    parser.add_argument("--arch", choices=list(ARCHITECTURES), nargs="+", default=list(ARCHITECTURES))
    parser.add_argument("--algo", choices=["ppo", "sac", "td3"], default="ppo")
    parser.add_argument("--full", action="store_true", help="afficher les couches, pas seulement le total")
    args = parser.parse_args()
    for arch in args.arch:
        text = describe(arch, args.algo)
        print(f"== {arch} ({args.algo})\n{text if args.full else text.splitlines()[-1]}\n")


if __name__ == "__main__":
    main()
