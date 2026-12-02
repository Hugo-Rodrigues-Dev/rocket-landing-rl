"""Réglages propres à PPO et SAC ; l'environnement et le protocole sont partagés."""

from stable_baselines3 import PPO, SAC

from rocket_hugo.ppo.direct import PPO_SETTINGS as PPO_SETTINGS
from rocket_hugo.sac.direct import SAC_SETTINGS as SAC_SETTINGS

ALGORITHMS = {"ppo": PPO, "sac": SAC}


# Construit le modèle avec la même taille de couches, puis applique les réglages de son algorithme.
def make_model(name, env, seed):
    settings = PPO_SETTINGS if name == "ppo" else SAC_SETTINGS
    return ALGORITHMS[name](
        "MlpPolicy",
        env,
        seed=seed,
        device="cpu",
        gamma=0.995,
        learning_rate=3e-4,
        policy_kwargs={"net_arch": [32, 32]},
        **settings,
    )
