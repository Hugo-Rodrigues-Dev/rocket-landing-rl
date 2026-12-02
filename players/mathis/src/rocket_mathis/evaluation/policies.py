"""Les politiques : un PD, un modèle SB3 entraîné ou le hasard, derrière une même interface.

    policy = make_policy("burn", config)               # PD à un seul allumage
    policy = make_policy("runs/x/best_model.zip", config)
    action = policy(obs)

Registre : POLICIES associe un nom à une fabrique ; tout autre nom est un chemin de modèle (.zip).
"""

from collections.abc import Callable
from pathlib import Path

import numpy as np

from rocket_mathis.control import PDController, SingleBurnController
from rocket_mathis.env.config import EnvConfig
from rocket_mathis.env.observation import action_size, obs_size

Policy = Callable[[np.ndarray], np.ndarray]  # une observation → une action
BatchPolicy = Callable[[np.ndarray], np.ndarray]  # observations (n, obs) → actions (n, action)

# Taille d'observation d'un modèle → phase où il a été entraîné (pour les messages d'erreur)
_OBS_HINTS = {
    21: "modèle d'avant l'étape 6 (git checkout 189cc9e)",
    26: "modèle des phases 0 et 1 (--phase 0 ou 1)",
    27: "modèle de phase 2 (--phase 2)",
    32: "modèle de phase 3 (--phase 3)",
}


def batched(policy: Policy) -> BatchPolicy:
    """Politique d'une observation (le PD) → politique en lot."""
    return lambda observations: np.stack([policy(obs) for obs in observations])


def random_policy(config: EnvConfig, seed: int = 0) -> Policy:
    rng = np.random.default_rng(seed)
    size = action_size(config)
    return lambda obs: rng.uniform(-1, 1, size=size)


def load_policy(path: str, config: EnvConfig | None = None) -> Policy:
    """Politique déterministe d'un modèle SB3, vérifiée contre l'observation et les actions de `config`.

    Un modèle d'une phase précédente se rejoue tel quel : l'observation d'une phase prolonge celle
    de la précédente (26 → 27 avec le carburant → 32 avec le pont), il en lit les premières valeurs.
    Marche aussi en lot (observations (n, obs)).
    """
    from stable_baselines3 import PPO, SAC, TD3

    config = config or EnvConfig()
    name = Path(path).as_posix().lower()
    algo = SAC if "sac" in name else TD3 if "td3" in name else PPO
    model = algo.load(path, device="cpu")
    got, expected = model.observation_space.shape[0], obs_size(config)
    if got > expected or got not in _OBS_HINTS:
        hint = _OBS_HINTS.get(got, "?")
        raise SystemExit(f"{path} attend {got} observations, l'environnement en donne {expected} : {hint}")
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
