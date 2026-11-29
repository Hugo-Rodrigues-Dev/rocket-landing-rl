"""Évaluation selon le contrat : 100 épisodes, graines 10 000 à 10 099, politique déterministe.

uv run python -m rocket_mathis.evaluate pd                     # contrôleur PD de référence
uv run python -m rocket_mathis.evaluate burn --phase 2         # PD à un seul allumage (phase 2)
uv run python -m rocket_mathis.evaluate random                 # actions au hasard
uv run python -m rocket_mathis.evaluate models/ppo-phase0.zip  # modèle SB3 entraîné
"""

import argparse
import json
from collections import Counter
from collections.abc import Callable

import numpy as np

from rocket_mathis.config import EnvConfig, add_config_args, config_from_args
from rocket_mathis.env import RocketLandingEnv, action_size

EVAL_SEEDS = range(10_000, 10_100)  # réservées à l'évaluation : ne jamais entraîner dessus

Policy = Callable[[np.ndarray], np.ndarray]


def evaluate(policy: Policy, config: EnvConfig | None = None, seeds=EVAL_SEEDS) -> dict:
    env = RocketLandingEnv(config)
    outcomes, returns, distances, impact_speeds, impact_tilts = Counter(), [], [], [], []
    fuel, ignitions = [], []
    for seed in seeds:
        obs, _ = env.reset(seed=seed)
        total, done = 0.0, False
        while not done:
            obs, reward, terminated, truncated, info = env.step(policy(obs))
            total += reward
            done = terminated or truncated
        outcomes[info["outcome"]] += 1
        returns.append(total)
        if info["is_success"]:
            distances.append(info["distance_to_center"])
            if "fuel_remaining" in info:
                fuel.append(info["fuel_remaining"])
                ignitions.append(info["ignitions"])
        if "impact_speed" in info:
            impact_speeds.append(info["impact_speed"])
            impact_tilts.append(info["impact_tilt_deg"])
    env.close()
    n = len(returns)
    return {
        "episodes": n,
        "success_rate": outcomes["landed"] / n,
        "precision_median_m": float(np.median(distances)) if distances else None,
        "impact_speed_mean": float(np.mean(impact_speeds)) if impact_speeds else None,
        "impact_tilt_mean_deg": float(np.mean(impact_tilts)) if impact_tilts else None,
        "return_mean": float(np.mean(returns)),
        "fuel_remaining_mean_kg": float(np.mean(fuel)) if fuel else None,  # contrat : phase 2 et au-delà
        "ignitions_mean": float(np.mean(ignitions)) if ignitions else None,  # idem, sur les réussites
        "outcomes": dict(outcomes),
    }


def random_policy(seed: int = 0, size: int = 3) -> Policy:
    rng = np.random.default_rng(seed)
    return lambda obs: rng.uniform(-1, 1, size=size)


def main():
    parser = argparse.ArgumentParser(description="Évaluation selon le contrat")
    parser.add_argument("policy", help="pd, burn, random, ou chemin d'un modèle SB3 (.zip)")
    add_config_args(parser)
    args = parser.parse_args()
    config = config_from_args(args)
    if args.policy == "pd":
        from rocket_mathis.baseline_pd import PDController

        policy = PDController(config)
    elif args.policy == "burn":
        from rocket_mathis.baseline_pd import SingleBurnController

        policy = SingleBurnController(config)
    elif args.policy == "random":
        policy = random_policy(size=action_size(config))
    else:
        from rocket_mathis.video import load_policy

        policy = load_policy(args.policy, config)
    print(json.dumps(evaluate(policy, config), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
