"""Affinage PPO grouped sur barge à vagues, avec RCS en phase 4."""

import argparse
import functools
import sys
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.logger import HumanOutputFormat, Logger
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

from rocket_common.tracking import RunInfo, start_trackers
from rocket_mathis.env.observation import LAYOUTS
from rocket_quentin.common.evaluation import CONTRACT_SEEDS, evaluate_policy
from rocket_quentin.ppo.contract_v2_env import ContractV2TerminalEnv
from rocket_quentin.ppo.settling_env import BASE_OBSERVATIONS, GAMMA, SettlingEnv
from rocket_quentin.ppo.settling_policy import SettlingEncoder, warm_start
from rocket_quentin.ppo.terminal_env import TerminalEnv
from rocket_quentin.ppo.terminal_experiment import EVALUATION_BATCH_SIZE, flights, load_bank, summarise
from rocket_quentin.ppo.train_grouped import write_result
from rocket_quentin.tracking import (
    TRAINING_TAG,
    add_wandb_argument,
    configure_wandb,
    evaluation_metrics,
    log_training_checkpoint,
    track_evaluation,
)

DEV_SEEDS = range(5100, 5120)
HOLDOUT_SEEDS = range(5200, 5260)
THRESHOLDS = {3: 0.8, 4: 0.75}


def predict(model, obs, phase):
    action, _ = model.predict(obs[: model.observation_space.shape[0]], deterministic=True)
    return np.pad(action, (0, 3)) if phase == 4 and len(action) == 3 else action


def score(model, phase, seeds, *, rcs=True, deck_frame=None):
    context = model.observation_space.shape[0] > BASE_OBSERVATIONS
    deck_frame = getattr(model, "deck_frame", False) if deck_frame is None else deck_frame
    rcs_effort = []

    def policy(obs):
        action = predict(model, obs, phase)
        if phase == 4:
            if not rcs:
                action = action.copy()
                action[3:] = 0
            rcs_effort.append(np.abs(action[3:]).mean())
        return action

    result = evaluate_policy(
        policy,
        seeds,
        phase=phase,
        env_factory=lambda: SettlingEnv(phase, context=context, deck_frame=deck_frame),
    )
    if rcs_effort:
        result["rcs_mean_abs_fraction"] = float(np.mean(rcs_effort))
    result["threshold"] = THRESHOLDS[phase]
    result["validated"] = result["success_rate"] >= THRESHOLDS[phase]
    return result


def collect_starts(model, phase, seeds, deck_frame=False, wave_scale=1.0):
    starts = []
    env = SettlingEnv(phase, deck_frame=deck_frame, wave_scale=wave_scale)
    try:
        for seed in seeds:
            obs, _ = env.reset(seed=seed)
            heights = iter((7.0, 4.0, 2.0, 0.8))
            target = next(heights)
            while True:
                if 0 < obs[2] * 100 <= target and np.linalg.norm(obs[:2]) * 100 < 7:
                    starts.append(env.capture_approach())
                    target = next(heights, None)
                    if target is None:
                        break
                obs, _, ended, truncated, info = env.step(predict(model, obs, phase))
                if ended or truncated or "impact_speed_m_s" in info:
                    break
    finally:
        env.close()
    return starts


class SelectCheckpoint(BaseCallback):
    def __init__(
        self,
        phase,
        interval,
        out,
        trackers,
        warmup,
        context_columns,
        terminal=None,
        approach=None,
        probe_episodes=20,
        handover=4.0,
        eval_batch_size=EVALUATION_BATCH_SIZE,
        contract_v2=False,
    ):
        self.terminal = terminal
        self.approach = approach
        self.handover = handover
        self.eval_batch_size = eval_batch_size
        self.contract_v2 = contract_v2
        self.probe_seeds = range(DEV_SEEDS.start, DEV_SEEDS.start + probe_episodes)
        super().__init__()
        self.phase, self.interval, self.out, self.trackers = phase, interval, out, trackers
        self.warmup = warmup
        self.context_columns = context_columns
        self.probes = []
        self.best = None
        self.frozen, self.hooks = [], []

    def _on_training_start(self):
        if self.warmup:
            policy = self.model.policy
            actor_parameters = [
                *policy.pi_features_extractor.parameters(),
                *policy.mlp_extractor.policy_net.parameters(),
                *policy.action_net.parameters(),
                policy.log_std,
            ]
            if self.phase == 3:
                weight = policy.pi_features_extractor.encoders["contexte"][0].weight
                self.frozen = [p for p in actor_parameters if p is not weight]

                def only_new_inputs(gradient):
                    gradient = gradient.clone()
                    gradient[:, : self.context_columns] = 0
                    return gradient

                self.hooks = [weight.register_hook(only_new_inputs)]
            else:
                self.frozen = [
                    *policy.pi_features_extractor.parameters(),
                    *policy.mlp_extractor.policy_net.parameters(),
                ]

                def only_rcs(gradient):
                    gradient = gradient.clone()
                    gradient[:3] = 0
                    return gradient

                masked = [*policy.action_net.parameters(), policy.log_std]
                self.hooks = [p.register_hook(only_rcs) for p in masked]
            for parameter in self.frozen:
                parameter.requires_grad_(False)
        self._probe()

    def _unfreeze(self):
        for hook in self.hooks:
            hook.remove()
        for parameter in self.frozen:
            parameter.requires_grad_(True)
        self.frozen, self.hooks = [], []

    def _on_rollout_start(self):
        if self.hooks and self.num_timesteps >= self.warmup:
            self._unfreeze()
            print(f"Affinage de toutes les commandes à {self.num_timesteps} décisions.", flush=True)
        if self.num_timesteps and self.num_timesteps % self.interval == 0:
            self._probe()

    def _on_step(self):
        return True

    def _on_training_end(self):
        self._unfreeze()
        self._probe()

    def _probe(self):
        if self.terminal is None:
            metrics = score(self.model, self.phase, self.probe_seeds)
        else:
            rows, _ = flights(
                self.model,
                self.probe_seeds,
                self.phase,
                self.terminal,
                approach=self.approach,
                handover=self.handover,
                batch_size=self.eval_batch_size,
                contract_v2=self.contract_v2,
                physics="suspended" if self.contract_v2 else "reference",
            )
            metrics = summarise(rows)
        distance = metrics["precision_median_m"]
        motor_off = metrics["motor_off_on_landing"] if self.terminal is False else 0
        rank = (metrics["success_rate"], motor_off, -distance if distance is not None else -100.0)
        record = {"steps": self.num_timesteps, **metrics}
        self.probes.append(record)
        self.model.save(self.out / f"step-{self.num_timesteps}.zip")
        if (self.terminal is None or self.num_timesteps) and (self.best is None or rank > self.best):
            self.best = rank
            self.model.save(self.out / "best_model.zip")
            write_result(record, self.out / "best_development.json")
        else:
            print(f"{self.num_timesteps} décisions | développement {metrics['outcomes']}", flush=True)
        eval_metrics = evaluation_metrics(metrics, "eval/")
        for tracker in self.trackers:
            tracker.writer().write(eval_metrics, {}, self.num_timesteps)


def monitored_env(
    phase,
    starts,
    approach_share,
    deck_frame,
    wave_scale,
    terminal=None,
    measured=False,
    centered=False,
    control_hz=10,
    mathis_landing=False,
    restart_cost=0.0,
    lateral_reward=0.0,
    support_reward=0.0,
    soft_contact_reward=0.0,
    contract_v2=False,
):
    torch.set_num_threads(1)
    kwargs = {
        "starts": starts,
        "approach_share": approach_share,
        "deck_frame": deck_frame,
        "wave_scale": wave_scale,
    }
    if terminal is None:
        return Monitor(SettlingEnv(phase, shaping=True, **kwargs))
    terminal_env = TerminalEnv
    if contract_v2:
        # Comme lors de la campagne initiale, les sorties RCS sont ajoutées au transfert en phase 4.
        terminal_env = functools.partial(ContractV2TerminalEnv, suspension=True, use_rcs=phase == 4)
    return Monitor(
        terminal_env(
            phase,
            auto_cut=terminal,
            terminal_reward=True,
            measured_reward=measured,
            centered_throttle=centered,
            control_hz=control_hz,
            mathis_landing=mathis_landing,
            restart_cost=restart_cost,
            lateral_reward=lateral_reward,
            support_reward=support_reward,
            soft_contact_reward=soft_contact_reward,
            **kwargs,
        )
    )


def train(args):
    args.out.mkdir(parents=True)
    source = PPO.load(args.checkpoint, device="cpu")
    if source.observation_space.shape != (BASE_OBSERVATIONS,) and not getattr(
        source, "direct_settling", False
    ):
        raise ValueError("Repars du checkpoint original ou d'un checkpoint issu du PPO direct.")
    v1 = LAYOUTS["v1"]
    context_columns = len(v1.indices(v1.groups["contexte"], BASE_OBSERVATIONS))
    deck_frame = args.deck_frame or getattr(source, "deck_frame", False)
    if args.bank and deck_frame:
        raise ValueError("La banque d'états terminale utilise le repère de cap du checkpoint d'origine.")
    terminal = (args.motor == "auto") if args.bank else None
    control_hz = args.terminal_hz or getattr(source, "terminal_hz", 10)
    mathis_landing = args.landing_rules == "mathis"
    centered = args.centered_throttle or (not args.scratch and getattr(source, "centered_throttle", False))
    approach = PPO.load(args.approach, device="cpu") if args.approach else None
    if args.bank:
        starts = load_bank(
            args.bank,
            args.phase,
            args.bank_height,
            control_hz,
            contract_v2=args.contract_v2_suspension,
        )
    else:
        starts = collect_starts(
            source, args.phase, range(3000 + 64 * args.seed, 3048 + 64 * args.seed), deck_frame
        )
    print(f"{len(starts)} états d'approche enregistrés.", flush=True)
    if not starts:
        raise RuntimeError("Aucune trajectoire d'entraînement n'a fourni d'état d'approche.")
    settings = {
        "learning_rate": args.learning_rate,
        "n_steps": 512,
        "batch_size": 256,
        "n_epochs": 6,
        "gamma": GAMMA ** (10 / control_hz),
        "gae_lambda": 0.95,
        "clip_range": 0.15,
        "ent_coef": 0.0005,
        "target_kl": 0.015,
    }
    write_result(
        {
            **settings,
            "checkpoint": str(args.checkpoint),
            "seed": args.seed,
            "device": args.device,
            "n_envs": args.envs,
            "steps": args.steps,
            "phase": args.phase,
            "bank": str(args.bank) if args.bank else None,
            "bank_heights": args.bank_height,
            "terminal_hz": control_hz,
            "landing_rules": args.landing_rules if args.bank else None,
            "simulator_protocol": "contract-v2" if args.contract_v2_suspension else "pre-contract-v2",
            "restart_cost": args.restart_cost,
            "lateral_reward": args.lateral_reward,
            "support_reward": args.support_reward,
            "soft_contact_reward": args.soft_contact_reward,
            "handover_height_m": args.handover_height if args.approach else None,
            "motor": args.motor if args.bank else None,
            "measured_reward": args.measured_reward,
            "scratch": args.scratch,
            "centered_throttle": centered,
            "probe_episodes": args.probe_episodes,
            "eval_batch_size": args.eval_batch_size if args.bank else None,
            "approach": str(args.approach) if args.approach else None,
            "approach_share": args.approach_share,
            "warmup": args.warmup,
            "exploration_log_std": args.log_std,
            "deck_frame": deck_frame,
            "wave_scale": args.wave_scale,
            "throttle_log_std": args.throttle_log_std,
            "near_deck_states": len(starts),
        },
        args.out / "config.json",
    )
    trackers = start_trackers(
        ["wandb"],
        RunInfo(
            name=args.out.name,
            run_dir=args.out.resolve(),
            params={
                "phase": args.phase,
                "seed": args.seed,
                "steps": args.steps,
                **settings,
                "simulator_protocol": "contract-v2" if args.contract_v2_suspension else "pre-contract-v2",
                "physics": "suspended" if args.contract_v2_suspension else "reference",
            },
            group="quentin",
            tags=[TRAINING_TAG, f"phase{args.phase}", "ppo", "grouped", "stabilisation"],
        ),
        args.out.parent,
        wandb=configure_wandb(args.wandb),
    )
    vector_env = None
    try:
        factory = functools.partial(
            monitored_env,
            args.phase,
            starts,
            args.approach_share,
            deck_frame,
            args.wave_scale,
            terminal,
            args.measured_reward,
            centered,
            control_hz,
            mathis_landing,
            args.restart_cost,
            args.lateral_reward,
            args.support_reward,
            args.soft_contact_reward,
            contract_v2=args.contract_v2_suspension,
        )
        vectorizer = SubprocVecEnv if args.envs > 1 else DummyVecEnv
        vector_env = vectorizer([factory] * args.envs)
        model = PPO(
            "MlpPolicy",
            vector_env,
            seed=args.seed,
            device=args.device,
            **settings,
            policy_kwargs={
                "features_extractor_class": SettlingEncoder,
                "net_arch": [256],
                "share_features_extractor": False,
                "log_std_init": args.log_std,
            },
        )
        if not args.scratch:
            warm_start(model, source)
        with torch.no_grad():
            model.policy.log_std.fill_(args.log_std)
            if args.throttle_log_std is not None:
                model.policy.log_std[0] = args.throttle_log_std
        model.direct_settling = True
        model.deck_frame = deck_frame
        if terminal is not None:
            model.terminal_auto_cut = terminal
            model.centered_throttle = centered
            model.terminal_specialist = approach is not None
            model.terminal_handover = args.handover_height
            model.terminal_hz = control_hz
            model.mathis_landing = mathis_landing
            if args.contract_v2_suspension and args.phase == 4 and args.approach is not None:
                model.terminal_approach_checkpoint = args.approach.read_bytes()
        model.set_logger(
            Logger(
                folder=None,
                output_formats=[
                    HumanOutputFormat(sys.stdout),
                    *(tracker.writer() for tracker in trackers),
                ],
            )
        )
        select = SelectCheckpoint(
            args.phase,
            args.probe_every or args.envs * settings["n_steps"] * (16 if terminal is not None else 8),
            args.out,
            trackers,
            args.warmup,
            context_columns,
            terminal,
            approach,
            args.probe_episodes,
            args.handover_height,
            args.eval_batch_size,
            contract_v2=args.contract_v2_suspension,
        )
        model.learn(args.steps, callback=select)
        model.save(args.out / "final.zip")
        report_path = args.out / "development.json"
        write_result(select.probes, report_path)
        for tracker in trackers:
            log_training_checkpoint(tracker.run, args.out / "best_model.zip", args.out / "final.zip")
            tracker.artifact(report_path.resolve())
    finally:
        if vector_env is not None:
            vector_env.close()
        for tracker in trackers:
            tracker.finish()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    learning = commands.add_parser("train")
    learning.add_argument("checkpoint", type=Path)
    learning.add_argument("--phase", type=int, choices=THRESHOLDS, required=True)
    learning.add_argument("--out", type=Path, required=True)
    learning.add_argument("--seed", type=int, default=0)
    learning.add_argument("--envs", type=int, default=6)
    learning.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    learning.add_argument("--steps", type=int, default=196_608)
    learning.add_argument("--learning-rate", type=float, default=8e-5)
    learning.add_argument("--approach-share", type=float, default=0.8)
    learning.add_argument("--bank", type=Path)
    learning.add_argument("--contract-v2-suspension", action="store_true")
    learning.add_argument("--terminal-hz", type=int, choices=(10, 20))
    learning.add_argument("--landing-rules", choices=("contract", "mathis"), default="contract")
    learning.add_argument("--restart-cost", type=float, default=0.0)
    learning.add_argument("--lateral-reward", type=float, default=0.0)
    learning.add_argument("--support-reward", type=float, default=0.0)
    learning.add_argument("--soft-contact-reward", type=float, default=0.0)
    learning.add_argument("--bank-height", type=float, action="append", default=[])
    learning.add_argument("--handover-height", type=float, default=4.0)
    learning.add_argument("--scratch", action="store_true")
    learning.add_argument("--centered-throttle", action="store_true")
    learning.add_argument("--probe-every", type=int)
    learning.add_argument("--probe-episodes", type=int, default=20)
    learning.add_argument("--eval-batch-size", type=int, default=EVALUATION_BATCH_SIZE)
    learning.add_argument("--measured-reward", action="store_true")
    learning.add_argument("--motor", choices=("auto", "free"), default="auto")
    learning.add_argument("--approach", type=Path)
    learning.add_argument("--wave-scale", type=float, default=1.0)
    learning.add_argument("--throttle-log-std", type=float)
    learning.add_argument("--deck-frame", action="store_true")
    learning.add_argument("--warmup", type=int, default=65536)
    learning.add_argument("--log-std", type=float, default=-2.2)
    add_wandb_argument(learning)
    testing = commands.add_parser("evaluate")
    testing.add_argument("checkpoint", type=Path)
    testing.add_argument("--phase", type=int, choices=THRESHOLDS, required=True)
    testing.add_argument("--split", choices=("development", "holdout", "contract"), default="development")
    testing.add_argument("--out", type=Path)
    add_wandb_argument(testing, evaluation=True)
    testing.add_argument("--deck-frame", action="store_true", default=None)
    testing.add_argument("--no-rcs", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.command == "train":
        if args.device == "cuda" and not torch.cuda.is_available():
            parser.error("CUDA est indisponible pour l'entraînement PPO.")
        contact_weights = (args.lateral_reward, args.support_reward, args.soft_contact_reward)
        if args.contract_v2_suspension and (args.bank is None or args.landing_rules != "contract"):
            parser.error("Le contrat v2 exige une banque dédiée et quatre contacts effectifs.")
        if (
            args.envs < 1
            or args.steps < 1
            or not 0 <= args.seed < 30
            or not 0 <= args.approach_share <= 1
            or args.warmup < 0
            or not -5 <= args.log_std <= 0
            or not 0 < args.learning_rate < 1
            or not 0 <= args.wave_scale <= 1
            or (args.bank is not None and (args.wave_scale != 1 or args.deck_frame))
            or ((args.measured_reward or args.centered_throttle or args.terminal_hz) and args.bank is None)
            or (args.landing_rules == "mathis" and args.bank is None)
            or not np.isfinite(args.restart_cost)
            or args.restart_cost < 0
            or (args.restart_cost > 0 and (args.bank is None or args.motor != "free"))
            or any(not np.isfinite(weight) or weight < 0 for weight in contact_weights)
            or (args.bank is None and any(contact_weights))
            or (args.scratch and (args.approach is None or args.warmup))
            or not np.isfinite(args.handover_height)
            or args.handover_height <= 0
            or not 1 <= args.probe_episodes <= 100
            or args.eval_batch_size < 1
            or (
                args.probe_every is not None
                and (args.probe_every <= 0 or args.probe_every % (args.envs * 512))
            )
            or (args.approach is not None and (args.bank is None or args.approach_share != 1))
            or (args.throttle_log_std is not None and not -5 <= args.throttle_log_std <= 0)
        ):
            parser.error("Paramètres de collecte ou d'entraînement invalides.")
        train(args)
    else:
        if args.no_rcs and args.phase != 4:
            parser.error("Le RCS est disponible en phase 4.")
        model = PPO.load(args.checkpoint, device="cpu")
        if hasattr(model, "terminal_auto_cut"):
            parser.error("Évalue ce checkpoint via rocket_quentin.ppo.terminal_experiment evaluate.")
        seeds = {"development": DEV_SEEDS, "holdout": HOLDOUT_SEEDS, "contract": CONTRACT_SEEDS}[args.split]
        config = {
            "checkpoint": str(args.checkpoint),
            "phase": args.phase,
            "split": args.split,
            "rcs_enabled": args.phase == 4 and not args.no_rcs,
            "deck_frame": args.deck_frame,
        }
        metrics = score(model, args.phase, seeds, rcs=not args.no_rcs, deck_frame=args.deck_frame)
        result = {**config, **metrics}
        write_result(result, args.out)
        track_evaluation(
            f"{args.checkpoint.stem}-settling-p{args.phase}-{args.split}",
            result,
            algorithm="ppo",
            mode=args.wandb,
            config=config,
            out=args.out,
        )


if __name__ == "__main__":
    main()
