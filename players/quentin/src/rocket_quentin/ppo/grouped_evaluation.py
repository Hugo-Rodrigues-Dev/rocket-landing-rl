"""Mesures déterministes sur les deux scènes avec les mêmes graines."""

from collections import Counter

import numpy as np

from rocket_mathis.evaluation.evaluate import EVAL_SEEDS


def evaluate(policy, config, *, env_factory, seeds=EVAL_SEEDS):
    env = env_factory(config)
    outcomes = Counter()
    returns, distances, speeds, tilts = [], [], [], []
    late_poses = 0
    try:
        for seed in seeds:
            obs, _ = env.reset(seed=seed)
            total = 0.0
            while True:
                obs, reward, terminated, truncated, info = env.step(policy(obs))
                total += reward
                if terminated or truncated:
                    break
            outcomes[info["outcome"]] += 1
            returns.append(total)
            if info["is_success"]:
                distances.append(info["distance_to_center"])
                late_poses += env.data.time > config.end.max_time + 1e-6
            if "impact_speed" in info:
                speeds.append(info["impact_speed"])
                tilts.append(info["impact_tilt_deg"])
    finally:
        env.close()

    return {
        "episodes": len(returns),
        "success_rate": outcomes["landed"] / len(returns),
        "precision_median_m": float(np.median(distances)) if distances else None,
        "impact_speed_mean": float(np.mean(speeds)) if speeds else None,
        "impact_tilt_mean_deg": float(np.mean(tilts)) if tilts else None,
        "return_mean": float(np.mean(returns)),
        "outcomes": dict(outcomes),
        "landings_after_30s": int(late_poses),
    }
