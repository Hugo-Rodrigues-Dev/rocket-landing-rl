"""L'environnement : la tâche du contrat au-dessus de la physique (sim/).

config.py       EnvConfig : la tâche (contrat, par phase) et les choix de l'agent
start.py        départ tiré au hasard
observation.py  disposition de l'observation et de l'action, encodage, décodage
state.py        les mesures d'une décision
reward.py       guidage, récompense de fin, termes de contact
outcomes.py     fins d'épisode
landing_env.py  RocketLandingEnv, qui assemble le tout
"""

from rocket_mathis.env.config import EnvConfig
from rocket_mathis.env.landing_env import RocketLandingEnv
from rocket_mathis.env.observation import OBS_LAYOUT, action_size, decode, obs_size

__all__ = ["OBS_LAYOUT", "EnvConfig", "RocketLandingEnv", "action_size", "decode", "obs_size"]
