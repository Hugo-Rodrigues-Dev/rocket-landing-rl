"""Création des modèles SB3 (PPO, SAC, TD3), politique déterministe, gel de la politique."""

import numpy as np
from stable_baselines3 import PPO, SAC, TD3
from stable_baselines3.common.noise import NormalActionNoise

from rocket_mathis.rl.networks import policy_kwargs


def deterministic(model):
    """Politique en lot du modèle SB3 : l'action moyenne, sans tirage."""
    return lambda observations: model.predict(observations, deterministic=True)[0]


def freeze_policy(model, frozen: bool) -> list[str]:
    """Fige (ou libère) tout ce qui décide de l'action : seul le critique (la valeur) apprend.

    Pour reprendre un modèle d'une phase précédente : son critique ne connaît pas la nouvelle tâche,
    et ses premières estimations fausses abîment la politique (transfert phase 2 → 3 : de 71 % à
    ~40 %). On l'échauffe d'abord, la politique figée. L'extracteur de caractéristiques, partagé
    par la politique et la valeur avec PPO, reste figé lui aussi. Rend les paramètres qui apprennent.
    """
    learning = []
    for name, param in model.policy.named_parameters():
        critic = name.startswith(("value_net.", "mlp_extractor.value_net.", "vf_features_extractor."))
        param.requires_grad = critic or not frozen
        if param.requires_grad:
            learning.append(name)
    return learning


def make_model(algo: str, env, gamma: float, seed: int, arch: str, ent_coef: float, device: str):
    """Algorithme `algo` avec le réseau `arch` (voir networks.py)."""
    net = policy_kwargs(arch)
    common = {"gamma": gamma, "seed": seed, "verbose": 0, "device": device, "policy_kwargs": net}
    if algo == "ppo":
        net["log_std_init"] = -0.5  # écart-type initial 0,6 au lieu de 1 : moins de chaos au début
        return PPO(
            "MlpPolicy",
            env,
            n_steps=1024,
            batch_size=256,
            n_epochs=10,
            learning_rate=3e-4,
            gae_lambda=0.95,
            clip_range=0.2,
            ent_coef=ent_coef,  # v5 : 0,005 par défaut, sinon l'écart-type s'effondre (v4)
            **common,
        )
    if algo == "td3":
        # bruit d'exploration gaussien sur l'action (SB3 n'en met aucun par défaut)
        noise = NormalActionNoise(mean=np.zeros(3), sigma=0.1 * np.ones(3))
        return TD3(
            "MlpPolicy",
            env,
            learning_rate=3e-4,
            buffer_size=1_000_000,
            learning_starts=10_000,
            batch_size=256,
            tau=0.005,
            policy_delay=2,
            action_noise=noise,
            **common,
        )
    return SAC(
        "MlpPolicy",
        env,
        learning_rate=3e-4,
        buffer_size=1_000_000,
        learning_starts=10_000,
        batch_size=256,
        tau=0.005,
        ent_coef="auto",
        **common,
    )
