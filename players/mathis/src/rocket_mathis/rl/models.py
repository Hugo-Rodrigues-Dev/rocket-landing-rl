"""Les algorithmes SB3 (PPO, SAC, TD3) et leurs réglages, politique déterministe, gel de la politique.

Registre : ALGORITHMS associe un nom à un Algorithm (classe SB3, nombre d'environnements par
défaut, hyperparamètres). Ajouter un algorithme revient à y ajouter une entrée.
"""

import importlib
import json
import re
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


def _sac(env, ent_coef: float) -> dict:
    return {
        "learning_rate": 3e-4,
        "buffer_size": 1_000_000,
        "learning_starts": 10_000,
        "batch_size": 256,
        "tau": 0.005,
        "ent_coef": "auto",
    }


def _td3(env, ent_coef: float) -> dict:
    n = env.action_space.shape[0]  # 3 actions, 6 avec les RCS
    return {
        "learning_rate": 3e-4,
        "buffer_size": 1_000_000,
        "learning_starts": 10_000,
        "batch_size": 256,
        "tau": 0.005,
        "policy_delay": 2,
        # bruit d'exploration gaussien sur l'action (SB3 n'en met aucun par défaut)
        "action_noise": NormalActionNoise(mean=np.zeros(n), sigma=0.1 * np.ones(n)),
    }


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


def make_model(
    algo: str, env, gamma: float, seed: int, arch: str, ent_coef: float, device: str
) -> BaseAlgorithm:
    """Algorithme `algo` (ALGORITHMS) avec le réseau `arch` (networks.ARCHITECTURES)."""
    spec = ALGORITHMS[algo]
    net = policy_kwargs(arch) | spec.policy
    return spec.cls(
        "MlpPolicy",
        env,
        gamma=gamma,
        seed=seed,
        verbose=0,
        device=device,
        policy_kwargs=net,
        **spec.settings(env, ent_coef),
    )


# Modules déplacés depuis l'enregistrement de certains modèles : ancien chemin → nouveau.
MOVED_MODULES = {"rocket_mathis.networks": "rocket_mathis.rl.networks"}


def load_model(path: str | Path, device: str = "cpu") -> BaseAlgorithm:
    """Charge un modèle SB3 enregistré (.zip), quel que soit l'algorithme et l'époque du code.

    L'algorithme se lit dans le fichier (PPO, SAC ou TD3 ont chacun leurs réglages). Le fichier garde
    aussi le chemin Python de la classe du réseau : pour un modèle enregistré avant le découpage en
    sous-modules (`rocket_mathis.networks.GroupedEncoder`), on reconstruit ses policy_kwargs avec le
    chemin actuel.
    """
    with zipfile.ZipFile(path) as archive:
        data = json.loads(archive.read("data"))
    algo = PPO if "n_epochs" in data else TD3 if "policy_delay" in data else SAC
    return algo.load(path, device=device, custom_objects=_moved_objects(data))


def _moved_objects(data: dict) -> dict:
    kwargs = data.get("policy_kwargs", {})
    extractor = kwargs.get("features_extractor_class", "")
    match = re.fullmatch(r"<class '(.+)\.(\w+)'>", extractor if isinstance(extractor, str) else "")
    if not match or match.group(1) not in MOVED_MODULES:
        return {}
    module = importlib.import_module(MOVED_MODULES[match.group(1)])
    readable = {k: v for k, v in kwargs.items() if not k.startswith(":") and k != "features_extractor_class"}
    return {"policy_kwargs": readable | {"features_extractor_class": getattr(module, match.group(2))}}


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
