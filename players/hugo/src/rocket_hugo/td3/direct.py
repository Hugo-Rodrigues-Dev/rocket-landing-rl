"""Construction et reprise de TD3 en commande directe."""

import numpy as np
from stable_baselines3 import TD3
from stable_baselines3.common.noise import NormalActionNoise


def make_direct_td3(env, params, policy_kwargs):
    # Le bruit explore les trois commandes normalisées pendant la collecte.
    noise = NormalActionNoise(
        mean=np.zeros(env.action_space.shape), sigma=np.full(env.action_space.shape, 0.1)
    )
    return TD3(
        "MlpPolicy",
        env,
        learning_starts=512,
        train_freq=4,
        action_noise=noise,
        policy_kwargs=policy_kwargs,
        **params,
    )


# Ralentit les mises à jour de l'acteur sans changer le taux des critiques TD3.
class DirectTD3(TD3):
    actor_learning_rate = None
    policy_warmup = False

    # Lors d'une reprise, collecte avec le modèle chargé et son bruit d'exploration.
    def _sample_action(self, learning_starts, action_noise=None, n_envs=1):
        threshold = 0 if self.policy_warmup else learning_starts
        return super()._sample_action(threshold, action_noise, n_envs)

    # SB3 fixe d'abord son taux commun, puis applique le taux propre à l'acteur.
    def _update_learning_rate(self, optimizers):
        super()._update_learning_rate(optimizers)
        if self.actor_learning_rate is not None:
            for group in self.actor.optimizer.param_groups:
                group["lr"] = self.actor_learning_rate
