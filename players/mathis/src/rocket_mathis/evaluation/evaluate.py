"""Évaluation selon le contrat : 100 épisodes, graines 10 000 à 10 099, politique déterministe.

uv run python -m rocket_mathis.evaluation.evaluate pd                     # PD de référence
uv run python -m rocket_mathis.evaluation.evaluate burn --phase 2         # PD à un seul allumage
uv run python -m rocket_mathis.evaluation.evaluate random                 # actions au hasard
uv run python -m rocket_mathis.evaluation.evaluate models/ppo-phase0.zip  # modèle SB3 entraîné
"""

import argparse
import json
from collections import Counter

import numpy as np

from rocket_mathis.env import EnvConfig, RocketLandingEnv
from rocket_mathis.env.config import add_config_args, config_from_args
from rocket_mathis.evaluation.policies import BatchPolicy, Policy, batched, make_policy, policy_config

EVAL_SEEDS = range(10_000, 10_100)  # réservées à l'évaluation : ne jamais entraîner dessus

BATCH = 20  # vols joués en même temps


def play(policy: BatchPolicy, envs: list[RocketLandingEnv], seeds) -> list[tuple[float, dict]]:
    """Un épisode déterministe par graine, len(envs) à la fois, en lockstep : la politique est
    appelée une fois par décision pour tous les vols en cours, et non une fois par vol.
    Les vols sont indépendants : le résultat est le même que joués un par un.
    Rend (retour, info finale) pour chaque graine, dans l'ordre des graines ; info["length"] est
    le nombre de décisions de l'épisode."""
    seeds, results = list(seeds), []
    for start in range(0, len(seeds), len(envs)):
        chunk = list(zip(envs, seeds[start : start + len(envs)], strict=False))
        obs = np.stack([env.reset(seed=seed)[0] for env, seed in chunk])
        totals, lengths, infos = np.zeros(len(chunk)), [0] * len(chunk), [None] * len(chunk)
        running = list(range(len(chunk)))
        while running:
            actions = policy(obs[running])
            for i, action in zip(running, actions, strict=True):
                obs[i], reward, terminated, truncated, info = chunk[i][0].step(action)
                totals[i] += reward
                lengths[i] += 1
                if terminated or truncated:
                    infos[i] = {**info, "length": lengths[i]}
            running = [i for i in running if infos[i] is None]
        results += zip(totals.tolist(), infos, strict=True)
    return results


def evaluate(policy: Policy, config: EnvConfig | None = None, seeds=EVAL_SEEDS, batch: bool = False) -> dict:
    """Mesures du contrat. `batch=True` : `policy` reçoit les observations en lot (modèle SB3).
    Sinon un vol à la fois : les PD gardent un état d'un pas à l'autre (allumage verrouillé)."""
    envs = [RocketLandingEnv(config) for _ in range(min(BATCH, len(seeds)) if batch else 1)]
    episodes = play(policy if batch else batched(policy), envs, seeds)
    for env in envs:
        env.close()
    outcomes, returns, distances, impact_speeds, impact_tilts = Counter(), [], [], [], []
    fuel, ignitions, flight_times, settle_times = [], [], [], []
    for total, info in episodes:
        outcomes[info["outcome"]] += 1
        returns.append(total)
        if info["is_success"]:
            distances.append(info["distance_to_center"])
            flight_times.append(info["touchdown_time"])
            settle_times.append(info["settle_time"])
            if "fuel_remaining" in info:
                fuel.append(info["fuel_remaining"])
                ignitions.append(info["ignitions"])
        if "impact_speed" in info:
            impact_speeds.append(info["impact_speed"])
            impact_tilts.append(info["impact_tilt_deg"])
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
        # sur les réussites : du départ au premier contact, puis du contact à la fusée immobile
        "flight_time_mean_s": float(np.mean(flight_times)) if flight_times else None,
        "settle_time_mean_s": float(np.mean(settle_times)) if settle_times else None,
        "outcomes": dict(outcomes),
    }


def main():
    parser = argparse.ArgumentParser(description="Évaluation selon le contrat")
    parser.add_argument("policy", help="pd, burn, random, ou chemin d'un modèle SB3 (.zip)")
    add_config_args(parser)
    args = parser.parse_args()
    config = policy_config(args.policy, config_from_args(args))  # un modèle garde son observation
    print(json.dumps(evaluate(make_policy(args.policy, config), config), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
