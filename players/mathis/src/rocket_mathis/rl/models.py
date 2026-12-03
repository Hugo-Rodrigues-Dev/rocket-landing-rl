"""Les algorithmes SB3 (PPO, SAC, TD3) et leurs réglages, politique déterministe, gel de la politique.

Registre : ALGORITHMS associe un nom à un Algorithm (classe SB3, nombre d'environnements par
défaut, hyperparamètres). Ajouter un algorithme revient à y ajouter une entrée.
"""

import json
import zipfile
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO, SAC, TD3
from stable_baselines3.common.base_class import BaseAlgorithm
from stable_baselines3.common.noise import NormalActionNoise

from rocket_mathis.rl.networks import policy_kwargs


def _ppo(env, ent_coef: float) -> dict:
    return {
        "n_steps": 1024,
        "batch_size": 256,
        "n_epochs": 10,
        "learning_rate": 3e-4,
        "gae_lambda": 0.95,
        "clip_range": 0.2,
        "ent_coef": ent_coef,  # v5 : 0,005 par défaut, sinon l'écart-type s'effondre (v4)
    }


# SAC et TD3 : réglages hors politique communs
OFF_POLICY = {
    "learning_rate": 3e-4,
    "buffer_size": 1_000_000,
    "learning_starts": 10_000,
    "batch_size": 256,
    "tau": 0.005,
}


def _sac(env, ent_coef: float) -> dict:
    return OFF_POLICY | {"ent_coef": "auto"}


def _td3(env, ent_coef: float) -> dict:
    n = env.action_space.shape[0]  # 3 actions, 6 avec les RCS
    # bruit d'exploration gaussien sur l'action (SB3 n'en met aucun par défaut)
    return OFF_POLICY | {"policy_delay": 2, "action_noise": NormalActionNoise(np.zeros(n), 0.1 * np.ones(n))}


@dataclass(frozen=True)
class Algorithm:
    """Un algorithme SB3 et ses réglages."""

    cls: type[BaseAlgorithm]
    n_envs: int  # environnements en parallèle par défaut
    settings: Callable[..., dict]  # (env, ent_coef) → hyperparamètres SB3
    policy: dict = field(default_factory=dict)  # ajouts aux policy_kwargs du réseau


ALGORITHMS = {
    # écart-type initial 0,6 au lieu de 1 : moins de chaos au début
    "ppo": Algorithm(PPO, n_envs=8, settings=_ppo, policy={"log_std_init": -0.5}),
    "sac": Algorithm(SAC, n_envs=1, settings=_sac),
    "td3": Algorithm(TD3, n_envs=1, settings=_td3),
}


# Exploration gSDE (Raffin et al. 2022, « Smooth exploration for robotic RL ») : le bruit dépend de
# l'état et ne change que tous les 4 pas, au lieu d'un tirage indépendant à chaque décision. Réglages
# des modèles PPO de rl-baselines3-zoo pour le contrôle continu (PyBullet) : log_std_init = −2.
SDE = {"use_sde": True, "sde_sample_freq": 4}


def make_model(
    algo: str,
    env,
    gamma: float,
    seed: int,
    arch: str,
    ent_coef: float,
    device: str,
    observation: str | None = None,
    sde: bool = False,
) -> BaseAlgorithm:
    """Algorithme `algo` (ALGORITHMS) avec le réseau `arch` (networks.ARCHITECTURES), pour
    l'observation `observation` ; `sde` : exploration gSDE (PPO)."""
    spec = ALGORITHMS[algo]
    net = policy_kwargs(arch, observation) | spec.policy
    if sde:
        if algo != "ppo":
            raise ValueError("gSDE n'est branché que pour PPO")
        net["log_std_init"] = -2.0
    return spec.cls(
        "MlpPolicy",
        env,
        gamma=gamma,
        seed=seed,
        verbose=0,
        device=device,
        policy_kwargs=net,
        **spec.settings(env, ent_coef),
        **(SDE if sde else {}),
    )


def load_model(path: str | Path, device: str = "cpu") -> BaseAlgorithm:
    """Charge un modèle SB3 enregistré (.zip) ; l'algorithme se lit dans le fichier (PPO, SAC et TD3
    ont chacun leurs réglages)."""
    with zipfile.ZipFile(path) as archive:
        data = json.loads(archive.read("data"))
    algo = PPO if "n_epochs" in data else TD3 if "policy_delay" in data else SAC
    return algo.load(path, device=device)


def deterministic(model: BaseAlgorithm):
    """Politique en lot du modèle SB3 : l'action moyenne, sans tirage."""
    return lambda observations: model.predict(observations, deterministic=True)[0]


def freeze_policy(model: BaseAlgorithm, frozen: bool) -> list[str]:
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
