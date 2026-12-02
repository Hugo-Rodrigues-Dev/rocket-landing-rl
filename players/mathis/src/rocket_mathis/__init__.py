"""Code de Mathis : environnement, agents, entraînement.

Dépendances à sens unique : sim → env → control, rl → evaluation → experiments, viz.

    sim/          la physique MuJoCo (scène, moteur, fusée, barge, capteurs)
    env/          la tâche du contrat (config, départ, observation, récompense, issues, env Gymnasium)
    control/      les PD écrits à la main
    rl/           réseaux, modèles, callbacks, jump start, entraînement
    evaluation/   politiques et évaluation du contrat
    experiments/  campagnes multi-graines, non-régression
    viz/          GIF, visualisation en direct, captures du journal
"""

import gymnasium as gym

gym.register(
    id="rocket_mathis/RocketLanding-v0", entry_point="rocket_mathis.env.landing_env:RocketLandingEnv"
)
