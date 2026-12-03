"""Les politiques : un PD, un modèle SB3 entraîné ou le hasard, derrière une même interface.

    policy = make_policy("burn", config)               # PD à un seul allumage
    policy = make_policy("runs/x/best_model.zip", config)
    action = policy(obs)

Registre : POLICIES associe un nom à une fabrique ; tout autre nom est un chemin de modèle (.zip).
"""

from collections.abc import Callable
from dataclasses import replace
from functools import cache

import numpy as np

from rocket_mathis.control import PDController, SingleBurnController
from rocket_mathis.env.config import EnvConfig
from rocket_mathis.env.observation import Layout, action_size, layout_of_size, obs_size

Policy = Callable[[np.ndarray], np.ndarray]  # une observation → une action
BatchPolicy = Callable[[np.ndarray], np.ndarray]  # observations (n, obs) → actions (n, action)


def batched(policy: Policy) -> BatchPolicy:
    """Politique d'une observation (le PD) → politique en lot."""
    return lambda observations: np.stack([policy(obs) for obs in observations])


def random_policy(config: EnvConfig, seed: int = 0) -> Policy:
    rng = np.random.default_rng(seed)
    size = action_size(config)
    return lambda obs: rng.uniform(-1, 1, size=size)


@cache
def _load(path: str):
    from rocket_mathis.rl.models import load_model

    return load_model(path)


def model_layout(path: str) -> Layout:
    """La version de l'observation qu'un modèle enregistré a apprise (lue à sa taille)."""
    return layout_of_size(_load(path).observation_space.shape[0])


def policy_config(name: str, config: EnvConfig) -> EnvConfig:
    """Le config pour rejouer `name` : un modèle garde la version d'observation qu'il a apprise
    (v1 pour les modèles d'avant l'étape 16), un PD lit toutes les versions."""
    if name in POLICIES:
        return config
    return replace(config, observation=model_layout(name).name)


def load_policy(path: str, config: EnvConfig | None = None) -> Policy:
    """Politique déterministe d'un modèle SB3, vérifiée contre l'observation et les actions de `config`.

    Un modèle d'une phase précédente se rejoue tel quel : l'observation d'une phase prolonge celle
    de la précédente, il en lit les premières valeurs. Marche aussi en lot (observations (n, obs)).
    """
    config = config or EnvConfig()
    model = _load(path)
    got, expected, learned = model.observation_space.shape[0], obs_size(config), model_layout(path)
    if learned.name != config.observation:
        raise SystemExit(
            f"{path} a appris l'observation {learned.name}, l'environnement donne {config.observation} : "
            "construire l'environnement avec policy_config(chemin, config)"
        )
    if got > expected:
        raise SystemExit(
            f"{path} attend {got} observations, l'environnement en donne {expected} : phase plus avancée"
        )
    actions, expected_actions = model.action_space.shape[0], action_size(config)
    if actions != expected_actions:
        hint = "modèle sans RCS (--set rcs_phase=4)" if actions == 3 else "modèle avec RCS"
        raise SystemExit(
            f"{path} commande {actions} actions, l'environnement en attend {expected_actions} : {hint}"
        )
    if got < expected:
        return lambda obs: model.predict(obs[..., :got], deterministic=True)[0]
    return lambda obs: model.predict(obs, deterministic=True)[0]


POLICIES: dict[str, Callable[[EnvConfig], Policy]] = {
    "pd": PDController,  # impulsions
    "burn": SingleBurnController,  # un seul allumage
    "random": random_policy,
}


def make_policy(name: str, config: EnvConfig) -> Policy:
    """Un nom du registre (pd, burn, random) ou le chemin d'un modèle SB3 (.zip).
    Les PD gardent un état d'un pas à l'autre : une politique neuve par vol."""
    factory = POLICIES.get(name)
    return factory(config) if factory else load_policy(name, config)
