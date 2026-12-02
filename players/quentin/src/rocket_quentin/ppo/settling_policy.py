"""Étend les entrées grouped et les commandes sans perdre la politique apprise."""

import torch
from torch import nn

from rocket_mathis.networks import GroupedEncoder
from rocket_quentin.ppo.settling_env import BASE_OBSERVATIONS


class SettlingEncoder(GroupedEncoder):
    def __init__(self, observation_space, group_dim=64, features_dim=256):
        super().__init__(observation_space, group_dim, features_dim)
        extras = torch.arange(BASE_OBSERVATIONS, observation_space.shape[0])
        self.idx_contexte = torch.cat((self.idx_contexte, extras))
        self.encoders["contexte"][0] = nn.Linear(len(self.idx_contexte), group_dim)


def warm_start(destination, source):
    """Les nouvelles colonnes et sorties valent zéro au premier vol déterministe."""
    old = source.policy.state_dict()
    new = destination.policy.state_dict()
    with torch.no_grad():
        for name, target in new.items():
            previous = old[name]
            if previous.shape == target.shape:
                target.copy_(previous)
            elif name.endswith("encoders.contexte.0.weight"):
                target.zero_()
                target[:, : previous.shape[1]].copy_(previous)
            elif name.startswith("action_net."):
                target.zero_()
                target[: previous.shape[0]].copy_(previous)
            elif name == "log_std":
                target.fill_(-2.3)
                target[: previous.shape[0]].copy_(previous)
            else:
                raise ValueError(f"Couche incompatible {name}: {previous.shape} → {target.shape}")
        destination.policy.load_state_dict(new)
