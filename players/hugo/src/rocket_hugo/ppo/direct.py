"""Construction de PPO en commande directe."""

import torch
from stable_baselines3 import PPO

PPO_SETTINGS = {"n_steps": 512, "batch_size": 128, "n_epochs": 5}


def make_direct_ppo(env, params, policy_kwargs, contact_focus):
    if env.reference:
        # Réglages de référence Mathis, avec le simulateur de Hugo.
        params["batch_size"] = 256
        policy_kwargs["net_arch"] = [256, 256]
        policy_kwargs["log_std_init"] = -0.5
        if env.cone_guidance:
            params["ent_coef"] = 0.005
        return PPO("MlpPolicy", env, n_steps=1024, n_epochs=10, policy_kwargs=policy_kwargs, **params)

    policy_kwargs["log_std_init"] = -1.8
    model = PPO("MlpPolicy", env, n_steps=1024, n_epochs=8, policy_kwargs=policy_kwargs, **params)
    if contact_focus:
        # Initialise une préférence pour une poussée basse et davantage d'exploration verticale.
        with torch.no_grad():
            model.policy.action_net.bias[0] = -0.4
            model.policy.log_std[:] = torch.tensor((-0.9, -2.3, -2.3))
    return model
