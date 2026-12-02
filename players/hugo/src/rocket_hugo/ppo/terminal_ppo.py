"""Collecte, entraîne et compare un relais PPO de phase 1."""

import argparse
import json
from hashlib import sha256
from math import isfinite
from pathlib import Path

import gymnasium as gym
import mujoco
import numpy as np
import torch
from stable_baselines3 import PPO

from rocket_hugo.simulation.phase1_env import MovingBargeEnv
from rocket_hugo.simulation.phases import OFFICIAL_SEEDS, PHASES
from rocket_hugo.simulation.vertical import MAX_DECISIONS
from rocket_hugo.training.direct_curriculum import (
    DIRECT_FEATURES,
    DirectCurriculum,
    direct_command,
    direct_observation,
    uses_deck_velocity,
)
from rocket_hugo.training.landing_experiment import evaluate

PHASE = 1
TRAIN_START_SEED = 4100
TRAIN_MAX_SEED = 7000
STATE = mujoco.mjtState.mjSTATE_INTEGRATION


# Les mesures brutes expriment la hauteur en centaines de mètres et la vitesse en unités de 20 m/s.
def ready_for_handover(observation, info, height_m):
    return (
        info["impact_vertical_m_s"] is None
        and 0 < float(observation[2]) * 100 <= height_m
        and observation[5] < 0
    )


class RelayPolicy:
    # Les deux politiques fournissent des commandes physiques dans le même espace d'actions.
    def __init__(self, approach, specialist, height_m):
        if not isfinite(height_m) or height_m <= 0:
            raise ValueError("La hauteur de relais doit être positive et finie.")
        self.approach = approach
        self.specialist = specialist
        self.height_m = height_m
        self.reset()

    def reset(self):
        self.handover_time_s = None

    # Le spécialiste conserve la main même si la fusée remonte après le relais.
    def command(self, observation, info):
        if self.handover_time_s is None and ready_for_handover(observation, info, self.height_m):
            self.handover_time_s = info["time_s"]
        policy = self.approach if self.handover_time_s is None else self.specialist
        return policy(observation)


def _checkpoint_id(path):
    return sha256(path.read_bytes()).hexdigest()


# Reproduit l'encodage et la conversion des commandes de train_direct.
def _policy(model):
    if model.action_space.shape != (3,) or model.observation_space.shape not in (
        (DIRECT_FEATURES,),
        (DIRECT_FEATURES + 2,),
    ):
        raise ValueError("Le relais exige un PPO en commande directe de phase 1.")
    deck_velocity = uses_deck_velocity(model.observation_space.shape, PHASE)

    def predict(observation):
        features = direct_observation(observation, observe_deck_velocity=deck_velocity)
        return direct_command(model.predict(features, deterministic=True)[0])

    return predict


# Capture le premier état de relais de chaque départ, y compris les approches difficiles.
def collect(approach, path, *, height_m, count):
    policy = _policy(PPO.load(approach, device="cpu"))
    env = MovingBargeEnv()
    size = mujoco.mj_stateSize(env.model, STATE)
    states, targets, decisions, seeds = [], [], [], []
    try:
        for seed in range(TRAIN_START_SEED, TRAIN_START_SEED + count):
            obs, info = env.reset(seed=seed)
            while not ready_for_handover(obs, info, height_m):
                obs, _, terminated, truncated, info = env.step(policy(obs))
                if terminated or truncated or info["impact_vertical_m_s"] is not None:
                    break
            else:
                state = np.empty(size)
                mujoco.mj_getState(env.model, env.data, state, STATE)
                states.append(state)
                targets.append(env._target_velocity.copy())
                decisions.append(env._decisions)
                seeds.append(seed)
    finally:
        env.close()
    if not states:
        raise ValueError("Aucun vol n'a atteint le relais avant le premier contact.")
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        states=states,
        targets=targets,
        decisions=decisions,
        seeds=seeds,
        height_m=height_m,
        approach_id=_checkpoint_id(approach),
    )
    print(f"{len(states)}/{count} départs enregistrés à {height_m:g} m dans {path}.", flush=True)


# Repart d'un état physique réel, avec le temps et la vitesse cible du pont du vol original.
class TerminalCurriculum(DirectCurriculum):
    def __init__(self, bank, *, observe_deck_velocity):
        super().__init__(
            0,
            phase=PHASE,
            braking=True,
            contact_focus=True,
            settle_focus=True,
            finish_focus=True,
            impact_focus=True,
            observe_deck_velocity=observe_deck_velocity,
        )
        self.states, self.targets, self.decisions = (bank[key] for key in ("states", "targets", "decisions"))
        seeds = bank["seeds"]
        size = mujoco.mj_stateSize(self.env.model, STATE)
        count = len(seeds)
        if (
            not count
            or seeds.shape != (count,)
            or not np.all((TRAIN_START_SEED <= seeds) & (seeds < TRAIN_MAX_SEED))
            or self.states.shape != (count, size)
            or self.targets.shape != (count, 2)
            or self.decisions.shape != (count,)
            or not np.all((0 <= self.decisions) & (self.decisions < MAX_DECISIONS))
            or not np.all(np.isfinite(self.states))
            or not np.all(np.isfinite(self.targets))
        ):
            raise ValueError("Banque incompatible avec la phase 1 ou contenant des graines réservées.")

    def reset(self, *, seed=None, options=None):
        self.env.reset(seed=seed)
        index = int(self.env.np_random.integers(len(self.states)))
        mujoco.mj_setState(self.env.model, self.env.data, self.states[index], STATE)
        self.env._target_velocity[:] = self.targets[index]
        self.env._decisions = int(self.decisions[index])
        mujoco.mj_forward(self.env.model, self.env.data)
        raw = self.env._observation(self.env._contacts()[0])
        return self._start_observation(raw, self.env._info("flying"))


# Affine une copie du PPO d'approche sur la fin du vol.
def train(approach, bank_path, out, *, seed, steps, learning_rate):
    model = PPO.load(approach, device="cpu", seed=seed, learning_rate=learning_rate, verbose=1)
    _policy(model)
    with np.load(bank_path, allow_pickle=False) as bank:
        approach_id = _checkpoint_id(approach)
        if bank["approach_id"].item() != approach_id:
            raise ValueError("La banque doit avoir été collectée avec ce PPO d'approche.")
        env = TerminalCurriculum(
            bank, observe_deck_velocity=uses_deck_velocity(model.observation_space.shape, PHASE)
        )
        height = float(bank["height_m"])
    try:
        model.set_env(env)
        model.set_random_seed(seed)
        model.relay_approach_id = approach_id
        model.relay_height_m = height
        out.mkdir(parents=True, exist_ok=False)
        config = {
            "seed": seed,
            "steps": steps,
            "learning_rate": learning_rate,
            "handover_m": height,
            "approach_id": approach_id,
            "bank": str(bank_path),
            "bank_size": len(env.states),
        }
        (out / "run.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
        model.learn(total_timesteps=steps, log_interval=1)
        model.save(out / "specialist.zip")
        print(f"Spécialiste enregistré dans {out / 'specialist.zip'}.", flush=True)
    finally:
        env.close()


def load_relay(approach_path, specialist_path):
    torch.set_num_threads(1)
    model = PPO.load(specialist_path, device="cpu")
    if getattr(model, "relay_approach_id", None) != _checkpoint_id(approach_path):
        raise ValueError("Le spécialiste doit être associé à son checkpoint d'approche d'origine.")
    return RelayPolicy(_policy(PPO.load(approach_path, device="cpu")), _policy(model), model.relay_height_m)


# Ajoute la télémétrie du relais au format de rapport déjà utilisé par Hugo.
class RelayFlight(gym.Wrapper):
    def __init__(self, relay):
        super().__init__(MovingBargeEnv())
        self.relay = relay

    def reset(self, **kwargs):
        self.relay.reset()
        obs, self.info = self.env.reset(**kwargs)
        return obs, self.info

    def command(self, obs):
        return self.relay.command(obs, self.info)

    def step(self, action):
        obs, reward, terminated, truncated, self.info = self.env.step(action)
        self.info["handover_time_s"] = self.relay.handover_time_s
        return obs, reward, terminated, truncated, self.info


def compare(approach, specialist, out, *, official):
    relay = load_relay(approach, specialist)
    seeds = OFFICIAL_SEEDS if official else PHASES[PHASE].development_seeds
    baseline_env, relay_env = MovingBargeEnv(), RelayFlight(relay)
    try:
        baseline = evaluate(baseline_env, relay.approach, seeds)
        combined = evaluate(relay_env, relay_env.command, seeds)
    finally:
        baseline_env.close()
        relay_env.close()
    pairs = list(zip(baseline["episodes"], combined["episodes"], strict=True))
    summary = {
        "phase": PHASE,
        "split": "official" if official else "development",
        "episodes": len(seeds),
        "handover_m": relay.height_m,
        "approach_checkpoint": str(approach),
        "specialist_checkpoint": str(specialist),
        "baseline_landed": baseline["landed"],
        "relay_landed": combined["landed"],
        "handover_count": sum(b["handover_time_s"] is not None for _, b in pairs),
        "gained_seeds": [b["seed"] for a, b in pairs if not a["is_success"] and b["is_success"]],
        "lost_seeds": [b["seed"] for a, b in pairs if a["is_success"] and not b["is_success"]],
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps({"summary": summary, "baseline": baseline, "relay": combined}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2), flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    collection = commands.add_parser("collect", help="Enregistre les états juste avant le contact.")
    training = commands.add_parser("train", help="Entraîne le PPO spécialiste.")
    evaluation = commands.add_parser("evaluate", help="Compare les deux politiques sur des départs complets.")
    for subcommand in (collection, training, evaluation):
        subcommand.add_argument("--approach", required=True, type=Path)
        subcommand.add_argument("--out", required=True, type=Path)
    collection.add_argument("--height", type=float, default=2.0)
    collection.add_argument("--count", type=int, default=256)
    training.add_argument("--bank", required=True, type=Path)
    training.add_argument("--seed", type=int, default=0)
    training.add_argument("--steps", type=int, default=65536)
    training.add_argument("--learning-rate", type=float, default=0.00003)
    evaluation.add_argument("--specialist", required=True, type=Path)
    evaluation.add_argument("--official", action="store_true")
    args = parser.parse_args(argv)
    torch.set_num_threads(1)
    if args.command == "collect":
        if (
            not isfinite(args.height)
            or not 0 < args.height < 80
            or not 1 <= args.count <= TRAIN_MAX_SEED - TRAIN_START_SEED
        ):
            parser.error("La hauteur doit être dans ]0, 80[ et le nombre de départs dans [1, 2900].")
        if args.out.suffix.lower() != ".npz":
            parser.error("La banque doit avoir l'extension .npz.")
        collect(args.approach, args.out, height_m=args.height, count=args.count)
    elif args.command == "train":
        if (
            not 0 <= args.seed < 1000
            or args.steps <= 0
            or not isfinite(args.learning_rate)
            or args.learning_rate <= 0
        ):
            parser.error("Fournis une graine de 0 à 999, des pas et un taux d'apprentissage positifs.")
        train(
            args.approach,
            args.bank,
            args.out,
            seed=args.seed,
            steps=args.steps,
            learning_rate=args.learning_rate,
        )
    else:
        compare(args.approach, args.specialist, args.out, official=args.official)


if __name__ == "__main__":
    main()
