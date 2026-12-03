"""L'environnement : la tâche du contrat au-dessus de la physique (sim/).

config.py       EnvConfig : la tâche (contrat, par phase) et les choix de l'agent
start.py        départ tiré au hasard
observation/    l'observation, une disposition par version (v1, v2), et l'action
state.py        les mesures d'une décision
reward.py       guidage, récompense de fin, termes de contact
outcomes.py     fins d'épisode
landing_env.py  RocketLandingEnv, qui assemble le tout
"""

from rocket_mathis.env.config import EnvConfig
from rocket_mathis.env.landing_env import RocketLandingEnv
from rocket_mathis.env.observation import LAYOUTS, action_size, decode, layout, obs_size

__all__ = ["LAYOUTS", "EnvConfig", "RocketLandingEnv", "action_size", "decode", "layout", "obs_size"]
