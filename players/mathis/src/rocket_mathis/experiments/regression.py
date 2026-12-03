"""Non-régression : rejoue des vols de référence et compare, vol par vol, à un enregistrement.

    uv run python -m rocket_mathis.experiments.regression record ref.json   # avant un changement
    uv run python -m rocket_mathis.experiments.regression check ref.json    # après : identique ?

Pour un remaniement du code (même physique, mêmes décisions), tout doit être identique au bit
près : issue, retour, position finale et nombre de décisions de chaque vol. La vitesse de la
simulation est mesurée à part (informatif, elle varie d'une machine à l'autre).
"""

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

MODELS = Path(__file__).resolve().parents[3] / "models"
SEEDS = range(10_000, 10_040)
# (phase, politique) : PD à impulsions sur toutes les phases, PD à un seul allumage et modèle PPO
# de phase 2 (réseau grouped, RCS) là où ils s'appliquent.
CASES = [
    (0, "pd"),
    (1, "pd"),
    (2, "pd"),
    (3, "pd"),
    (2, "burn"),
    (3, "burn"),
    (2, str(MODELS / "ppo-grouped-phase2.zip")),
    (3, str(MODELS / "ppo-grouped-phase2.zip")),
]


def _flights(case: tuple[int, str]) -> tuple[str, list]:
    import torch

    torch.set_num_threads(1)
    from rocket_mathis.env import EnvConfig, RocketLandingEnv
    from rocket_mathis.evaluation.policies import make_policy, policy_config

    phase, name = case
    config = policy_config(name, EnvConfig(phase=phase))
    env = RocketLandingEnv(config)
    flights = []
    for seed in SEEDS:
        policy = make_policy(name, config)  # neuf à chaque vol : les PD ont un état
        obs, _ = env.reset(seed=seed)
        total, steps, done = 0.0, 0, False
        while not done:
            obs, reward, terminated, truncated, info = env.step(policy(obs))
            total, steps, done = total + reward, steps + 1, terminated or truncated
        flights.append([info["outcome"], total, steps, env.data.qpos[:3].tolist()])
    return f"phase {phase} {Path(name).name}", flights


def _speed(n: int = 3000) -> float:
    from rocket_mathis.env import EnvConfig, RocketLandingEnv

    env = RocketLandingEnv(EnvConfig(phase=3))
    action = np.zeros(env.action_space.shape)
    action[0] = 0.5
    env.reset(seed=0)
    start, seed = time.perf_counter(), 0
    for _ in range(n):
        *_, terminated, truncated, _ = env.step(action)
        if terminated or truncated:
            seed += 1
            env.reset(seed=seed)
    return n / (time.perf_counter() - start)


def record() -> dict:
    with ProcessPoolExecutor(len(CASES)) as pool:
        flights = dict(pool.map(_flights, CASES))
    return {"flights": flights, "speed": max(_speed() for _ in range(3))}  # meilleure de 3 : moins de bruit


def compare(reference: dict, current: dict) -> list[str]:
    differences = []
    for case, flights in reference["flights"].items():
        for seed, (before, after) in zip(
            SEEDS, zip(flights, current["flights"][case], strict=True), strict=True
        ):
            if before != after:
                differences.append(f"{case}, graine {seed} : {before[:3]} → {after[:3]}")
    return differences


def main():
    parser = argparse.ArgumentParser(description="Non-régression : vols de référence identiques ?")
    parser.add_argument("mode", choices=["record", "check"])
    parser.add_argument("file", type=Path)
    args = parser.parse_args()
    current = record()
    print(f"vitesse : {current['speed']:.0f} décisions/s (phase 3, un cœur)")
    if args.mode == "record":
        args.file.write_text(json.dumps(current), encoding="utf-8")
        print(f"{sum(len(f) for f in current['flights'].values())} vols enregistrés dans {args.file}")
        return
    reference = json.loads(args.file.read_text(encoding="utf-8"))
    print(f"référence : {reference['speed']:.0f} décisions/s")
    differences = compare(reference, current)
    for line in differences[:20]:
        print(line)
    print("identique" if not differences else f"{len(differences)} vols différents")
    sys.exit(1 if differences else 0)


if __name__ == "__main__":
    main()
