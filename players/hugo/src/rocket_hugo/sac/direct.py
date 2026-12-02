"""Construction et reprise de SAC en commande directe."""

from math import log

import torch
from stable_baselines3 import SAC

SAC_SETTINGS = {"batch_size": 128, "learning_starts": 1024, "train_freq": 4, "gradient_steps": 1}


def make_direct_sac(env, params, policy_kwargs):
    if env.reference:
        params["batch_size"] = 256
        policy_kwargs["net_arch"] = [256, 256]
        return SAC(
            "MlpPolicy", env, learning_starts=10_000, ent_coef="auto", policy_kwargs=policy_kwargs, **params
        )
    return SAC(
        "MlpPolicy",
        env,
        learning_starts=512,
        train_freq=4,
        ent_coef=0.03,
        policy_kwargs=policy_kwargs,
        **params,
    )


# Permet de reprendre l'apprentissage de SAC avec des réglages distincts pour l'acteur.
class DirectSAC(SAC):
    policy_warmup = False
    actor_learning_rate = None

    # Peut remplir la mémoire avec les actions stochastiques du réseau chargé.
    def _sample_action(self, learning_starts, action_noise=None, n_envs=1):
        threshold = 0 if self.policy_warmup else learning_starts
        return super()._sample_action(threshold, action_noise, n_envs)

    # SB3 réapplique son taux partagé à chaque mise à jour. Seul l'acteur reçoit le taux distinct.
    def _update_learning_rate(self, optimizers):
        super()._update_learning_rate(optimizers)
        if self.actor_learning_rate is not None:
            for group in self.actor.optimizer.param_groups:
                group["lr"] = self.actor_learning_rate


# Active la température apprise après chargement, en conservant les réseaux et leurs optimiseurs.
def enable_auto_alpha(model, initial_alpha):
    model.ent_coef = f"auto_{initial_alpha}"
    model.ent_coef_tensor = None
    model.log_ent_coef = torch.tensor([log(initial_alpha)], device=model.device, requires_grad=True)
    model.ent_coef_optimizer = torch.optim.Adam([model.log_ent_coef], lr=model.lr_schedule(1))
