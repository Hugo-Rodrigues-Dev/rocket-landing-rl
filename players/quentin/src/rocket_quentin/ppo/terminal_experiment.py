"""Profilage et évaluation de politiques directes sur les derniers mètres."""

import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from dataclasses import dataclass, field
from io import BytesIO
from itertools import batched
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO

from rocket_quentin.common.barge import HEAVE_AMPLITUDE
from rocket_quentin.common.env import ACTION_SIZES
from rocket_quentin.common.evaluation import CONTRACT_SEEDS
from rocket_quentin.ppo.actuator_env import ActuatorTerminalEnv
from rocket_quentin.ppo.contract_v2_env import V2_WAVE_TILT_DEG, ContractV2TerminalEnv
from rocket_quentin.ppo.settling_env import WIND_OBSERVATIONS, ApproachState
from rocket_quentin.ppo.terminal_env import TerminalEnv, remap_throttle
from rocket_quentin.tracking import add_wandb_argument, track_evaluation

HEIGHTS = (4.0, 2.0)
THRESHOLDS = {0: 0.95, 1: 0.9, 2: 0.85, 3: 0.8, 4: 0.75}
_TORCH_THREADS = 1
EVALUATION_BATCH_SIZE = 20
TERMINAL_PHYSICS = ("reference", "actuators", "suspended")


def action_for(model, obs, phase, action_size=None):
    action_size = ACTION_SIZES[phase] if action_size is None else action_size
    obs_size = model.observation_space.shape[0]
    obs = obs[..., :obs_size]
    missing = obs_size - obs.shape[-1]
    if phase < 4 and missing == WIND_OBSERVATIONS:
        # Le checkpoint de phase 4 reçoit deux composantes de vent nulles sur les phases précédentes.
        obs = np.pad(obs, [(0, 0)] * (obs.ndim - 1) + [(0, missing)])
    action, _ = model.predict(obs, deterministic=True)
    if getattr(model, "centered_throttle", False):
        action = remap_throttle(action)
    if action_size == 6 and action.shape[-1] == 3:
        action = np.pad(action, [(0, 0)] * (action.ndim - 1) + [(0, 3)])
    return action[..., :action_size]


@dataclass
class _Flight:
    env: TerminalEnv
    seed: int
    obs: np.ndarray
    height: float
    action: np.ndarray | None = None
    ticks_left: int = 0
    handover_time: float | None = None
    total_reward: float = 0.0
    entries: dict = field(default_factory=dict)
    dwell: dict = field(default_factory=lambda: {"approach": [], "after_contact": []})
    snapshots: list = field(default_factory=list)
    result: dict | None = None

    def finish(self, info, auto_cut, dwell_height):
        self.result = {
            "seed": self.seed,
            "auto_cut": auto_cut,
            "outcome": info["outcome"],
            "fall_after_contact": bool(info.get("out_of_bounds_tilt") and self.env.contact_time is not None),
            "distance_m": info.get("distance_to_center_m"),
            "fuel_kg": info.get("fuel_remaining_kg"),
            "impact_speed_m_s": info.get("impact_speed_m_s"),
            "impact_tilt_deg": info.get("impact_tilt_deg"),
            "handover_time_s": self.handover_time,
            "return": self.total_reward,
            "entries": self.entries,
            **({"below_height_samples": self.dwell} if dwell_height is not None else {}),
            **self.env.engine_metrics(),
        }


def flights(
    model,
    seeds,
    phase,
    auto_cut,
    *,
    collect=False,
    approach=None,
    handover=4.0,
    heights=HEIGHTS,
    control_hz=None,
    use_rcs=True,
    mathis_landing=None,
    dwell_height=None,
    batch_size=1,
    physics="reference",
    contract_v2=False,
):
    rate = getattr(model, "terminal_hz", 10) if control_hz is None else control_hz
    mathis_landing = getattr(model, "mathis_landing", False) if mathis_landing is None else mathis_landing
    if batch_size < 1:
        raise ValueError("La taille du lot de vols doit être positive.")
    if physics not in TERMINAL_PHYSICS:
        raise ValueError("La variante de physique demandée est inconnue.")
    if (physics == "suspended" and not contract_v2) or (contract_v2 and physics == "actuators"):
        raise ValueError("Le contrat v2 permet la scène de référence avec ou sans suspension.")
    if contract_v2 and mathis_landing:
        raise ValueError("Le contrat v2 exige quatre contacts effectifs sur le pont.")
    if collect and phase < 3:
        raise ValueError("La collecte des états d’approche couvre les phases 3 et 4.")
    options = dict(auto_cut=auto_cut, control_hz=rate, mathis_landing=mathis_landing)
    seeds = tuple(seeds)
    rows, snapshots = [], []
    with ExitStack() as cleanup:
        envs = []
        for _ in range(min(batch_size, len(seeds))):
            if contract_v2:
                env = ContractV2TerminalEnv(phase, suspension=physics == "suspended", **options)
            elif physics == "reference":
                env = TerminalEnv(phase, **options)
            else:
                env = ActuatorTerminalEnv(phase, **options)
            cleanup.callback(env.close)
            envs.append(env)
        for chunk in batched(seeds, batch_size):
            group = []
            for env, seed in zip(envs, chunk, strict=False):
                obs, _ = env.reset(seed=seed)
                group.append(_Flight(env, seed, obs, env.clearance()))
            active = group
            while active:
                pending = {}
                for flight in active:
                    env = flight.env
                    if dwell_height is not None and flight.height <= dwell_height:
                        segment = "approach" if env.contact_time is None else "after_contact"
                        flight.dwell[segment].append(env.geometry())
                    if (
                        approach is not None
                        and flight.handover_time is None
                        and 0 < flight.height <= handover
                        and env.contact_time is None
                    ):
                        flight.handover_time = float(env.data.time)
                        flight.ticks_left = 0
                    if not flight.ticks_left:
                        pilot = approach if approach is not None and flight.handover_time is None else model
                        pending.setdefault(pilot, []).append(flight)
                for pilot, ready in pending.items():
                    ticks = rate // getattr(pilot, "terminal_hz", 10)
                    if not ticks:
                        raise ValueError("Le réseau demande une fréquence supérieure à celle du simulateur.")
                    observations = np.stack([flight.obs for flight in ready])
                    action_size = ready[0].env.action_space.shape[0]
                    actions = action_for(pilot, observations, phase, action_size)
                    if action_size == 6 and not use_rcs:
                        actions = actions.copy()
                        actions[:, 3:] = 0
                    for flight, action in zip(ready, actions, strict=True):
                        flight.action = action
                        flight.ticks_left = ticks
                for flight in active:
                    env = flight.env
                    flight.ticks_left -= 1
                    flight.obs, reward, ended, truncated, info = env.step(flight.action)
                    flight.total_reward += reward
                    if ended or truncated:
                        flight.finish(info, auto_cut, dwell_height)
                        continue
                    height = env.clearance()
                    if collect and env.contact_time is None:
                        for boundary in heights:
                            if boundary not in flight.entries and flight.height > boundary >= height > 0:
                                flight.entries[boundary] = env.geometry()
                                flight.snapshots.append((flight.seed, boundary, env.capture_approach()))
                    flight.height = height
                active = [flight for flight in active if flight.result is None]
            rows.extend(flight.result for flight in group)
            snapshots.extend(snapshot for flight in group for snapshot in flight.snapshots)
    return rows, snapshots


def summarise(rows):
    outcomes = Counter(row["outcome"] for row in rows)
    landings = [row for row in rows if row["outcome"] == "landed"]
    soft = [row for row in rows if row["impact_speed_m_s"] is not None and row["impact_speed_m_s"] <= 2]

    def measure(records, key, aggregate=np.mean):
        values = [record[key] for record in records if record[key] is not None]
        return float(aggregate(values)) if values else None

    return {
        "episodes": len(rows),
        "success_rate": len(landings) / len(rows),
        "outcomes": dict(outcomes),
        "precision_median_m": measure(landings, "distance_m", np.median),
        "fuel_remaining_mean_kg": measure(landings, "fuel_kg"),
        **({"ignitions_mean": measure(landings, "ignitions")} if "ignitions" in rows[0] else {}),
        "impact_speed_mean_m_s": measure(rows, "impact_speed_m_s"),
        "impact_tilt_mean_deg": measure(rows, "impact_tilt_deg"),
        "soft_contacts": len(soft),
        "landed_after_soft_contact": sum(row["outcome"] == "landed" for row in soft),
        "falls_after_contact": sum(row["fall_after_contact"] for row in rows),
        "motor_off_on_landing": sum(not row["engine_on_at_end"] for row in landings),
        "post_contact_restarts": sum(row["post_contact_restarts"] for row in rows),
        "flights_with_restarts": sum(bool(row["post_contact_restarts"]) for row in rows),
        "powered_after_contact_mean_s": measure(soft, "powered_after_contact_s"),
        "first_off_after_contact_median_s": measure(soft, "first_off_relative_s", np.median),
        "last_shutdown_median_relative_s": measure(landings, "last_shutdown_relative_s", np.median),
        "handover_count": sum(row["handover_time_s"] is not None for row in rows),
    }


def geometry_quantiles(samples):
    return {
        "count": len(samples),
        "statistics": {
            key: {f"p{p}": float(np.percentile([sample[key] for sample in samples], p)) for p in (5, 50, 95)}
            for key in (samples[0] if samples else {})
        },
    }


def entry_quantiles(rows, heights=HEIGHTS):
    result = {}
    for height in heights:
        groups = {
            "all": rows,
            "landed": [row for row in rows if row["outcome"] == "landed"],
            "fallen": [row for row in rows if row["fall_after_contact"]],
        }
        result[height] = {}
        for group, data in groups.items():
            samples = [row["entries"][height] for row in data if height in row["entries"]]
            result[height][group] = geometry_quantiles(samples)
    return result


def save_bank(path, snapshots, rows, control_hz=10, *, contract_v2=False):
    if not snapshots:
        raise ValueError("Aucun vol n’a atteint une hauteur collectée avant son premier contact.")
    outcomes = {row["seed"]: row["outcome"] == "landed" for row in rows}
    seed, height, states = zip(*snapshots, strict=True)
    np.savez_compressed(
        path,
        seeds=seed,
        control_hz=control_hz,
        contract_v2=contract_v2,
        heights=height,
        success=[outcomes[s] for s in seed],
        simulation=[s.simulation for s in states],
        decisions=[s.decisions for s in states],
        fuel=[s.fuel for s in states],
        barge_target=[s.barge_target for s in states],
        wave_frequency=[s.wave_frequency for s in states],
        wave_phase=[s.wave_phase for s in states],
        wind_mean=[s.wind_mean if s.wind_mean is not None else np.zeros(2) for s in states],
        wind_gust=[s.wind_gust if s.wind_gust is not None else np.zeros(2) for s in states],
        thrust_force=[s.thrust_force for s in states],
    )


def load_bank(path, phase, selected_heights=(), control_hz=10, *, contract_v2=False):
    with np.load(path, allow_pickle=False) as data:
        if int(data.get("control_hz", 10)) != control_hz:
            raise ValueError("La banque a été collectée à une autre fréquence.")
        if bool(data.get("contract_v2", False)) != contract_v2:
            raise ValueError("La banque n’a pas été collectée avec la même physique.")
        seeds, heights, success = (data[k] for k in ("seeds", "heights", "success"))
        if np.any((10000 <= seeds) & (seeds < 10100)):
            raise ValueError("Le lot contient des graines du contrat.")
        fields = [
            data[k]
            for k in (
                "simulation",
                "decisions",
                "fuel",
                "barge_target",
                "wave_frequency",
                "wave_phase",
                "wind_mean",
                "wind_gust",
                "thrust_force",
            )
        ]
    strata = {}
    for i, (height, did_land) in enumerate(zip(heights, success, strict=True)):
        # Le reset standard tire uniformément dans le lot. Répartit les états entre les quatre strates.
        if selected_heights and height not in selected_heights:
            continue
        row = [field[i] for field in fields]
        if phase == 3:
            row[-3:-1] = [None, None]
        strata.setdefault((height, did_land), []).append(ApproachState(*row))
    if not strata:
        raise ValueError("Aucun état d'approche aux hauteurs demandées.")
    size = max(map(len, strata.values()))
    return tuple(group[i % len(group)] for group in strata.values() for i in range(size))


def profile_worker(job):
    path, seeds, phase, heights, control_hz, dwell_height, contract_v2 = job
    torch.set_num_threads(_TORCH_THREADS)
    model = PPO.load(path, device="cpu")
    options = {
        "control_hz": control_hz,
        "dwell_height": dwell_height,
        "contract_v2": contract_v2,
        "physics": "suspended" if contract_v2 else "reference",
    }
    automatic, snapshots = flights(
        model,
        seeds,
        phase,
        True,
        collect=True,
        heights=heights,
        **options,
    )
    free, _ = flights(model, seeds, phase, False, **options)
    return automatic, free, snapshots


def write_json(path, report):
    text = json.dumps(report, indent=2, ensure_ascii=False)
    path.write_text(text + "\n", encoding="utf-8")


def profile(args):
    seeds = range(args.start, args.start + args.count)
    if set(seeds).intersection(CONTRACT_SEEDS):
        raise ValueError("Le profil d'entraînement utilise des graines indépendantes du contrat.")
    args.out.mkdir(parents=True, exist_ok=False)
    heights = tuple(sorted(set((*HEIGHTS, *args.extra_height)), reverse=True))
    jobs = [
        (
            args.checkpoint,
            seeds[i :: args.jobs],
            args.phase,
            heights,
            args.hz,
            args.dwell_height,
            args.contract_v2_suspension,
        )
        for i in range(args.jobs)
    ]
    automatic, free, snapshots = [], [], []
    with ProcessPoolExecutor(max_workers=args.jobs) as executor:
        for auto_part, free_part, bank_part in executor.map(profile_worker, jobs):
            automatic.extend(auto_part)
            free.extend(free_part)
            snapshots.extend(bank_part)
            print(f"{len(automatic)} paires terminées.", flush=True)
    automatic.sort(key=lambda row: row["seed"])
    free.sort(key=lambda row: row["seed"])
    snapshots.sort(key=lambda state: (state[0], -state[1]))
    write_json(args.out / "flights.json", {"auto": automatic, "free": free})
    save_bank(args.out / "bank.npz", snapshots, automatic, args.hz, contract_v2=args.contract_v2_suspension)
    paired_outcomes = Counter(
        (left["outcome"] == "landed", right["outcome"] == "landed")
        for left, right in zip(automatic, free, strict=True)
    )
    result = {
        "phase": args.phase,
        "hz": args.hz,
        "seeds": [seeds.start, seeds.stop - 1],
        "auto": summarise(automatic),
        "free": summarise(free),
        "entries": entry_quantiles(automatic, heights),
        "bank_size": len(snapshots),
        "simulator_protocol": "contract-v2" if args.contract_v2_suspension else "pre-contract-v2",
        "paired_landings": {
            "both": paired_outcomes[(True, True)],
            "auto_only": paired_outcomes[(True, False)],
            "free_only": paired_outcomes[(False, True)],
            "neither": paired_outcomes[(False, False)],
        },
    }
    if args.dwell_height is not None:
        result["below_height_m"] = args.dwell_height
        result["below_height"] = {
            motor: {
                segment: geometry_quantiles(
                    [sample for row in rows for sample in row["below_height_samples"][segment]]
                )
                for segment in ("approach", "after_contact")
            }
            for motor, rows in (("auto", automatic), ("free", free))
        }
    write_json(args.out / "profile.json", result)
    print(json.dumps({k: result[k] for k in ("auto", "free", "bank_size")}, indent=2))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    profiling = commands.add_parser("profile")
    profiling.add_argument("checkpoint", type=Path)
    profiling.add_argument("--phase", type=int, choices=(3, 4), default=3)
    profiling.add_argument("--start", type=int, default=6000)
    profiling.add_argument("--count", type=int, default=256)
    profiling.add_argument("--jobs", type=int, default=8)
    profiling.add_argument("--hz", type=int, choices=(10, 20), default=10)
    profiling.add_argument("--extra-height", type=float, action="append", default=[])
    profiling.add_argument("--dwell-height", type=float)
    profiling.add_argument("--out", type=Path, required=True)
    profiling.add_argument("--contract-v2-suspension", action="store_true")
    add_wandb_argument(profiling, evaluation=True)
    testing = commands.add_parser("evaluate")
    testing.add_argument("checkpoint", type=Path)
    testing.add_argument("--phase", type=int, choices=THRESHOLDS, default=3)
    testing.add_argument("--motor", choices=("auto", "free"))
    testing.add_argument("--approach", type=Path)
    testing.add_argument("--height", type=float)
    testing.add_argument("--hz", type=int, choices=(10, 20))
    testing.add_argument("--no-rcs", action="store_true")
    testing.add_argument("--landing-rules", choices=("contract", "mathis"))
    testing.add_argument("--contract-version", choices=("legacy", "v2"), default="legacy")
    testing.add_argument("--physics", choices=TERMINAL_PHYSICS, default="reference")
    testing.add_argument("--split", choices=("holdout", "contract"), default="holdout")
    testing.add_argument(
        "--batch-size",
        type=int,
        help="Vols par lot (par défaut : 1 pour le contrat, 20 pour le lot indépendant).",
    )
    testing.add_argument("--out", type=Path, required=True)
    add_wandb_argument(testing, evaluation=True)
    args = parser.parse_args()
    if args.command == "profile":
        if not 1 <= args.jobs <= args.count:
            parser.error("Nombre de processus incompatible avec le nombre de vols.")
        if args.dwell_height is not None and (not np.isfinite(args.dwell_height) or args.dwell_height <= 0):
            parser.error("La hauteur de mesure doit être positive.")
        result = profile(args)
        track_evaluation(
            f"{args.checkpoint.stem}-terminal-profile-p{args.phase}",
            result,
            algorithm="ppo",
            mode=args.wandb,
            config={
                "checkpoint": str(args.checkpoint),
                "phase": args.phase,
                "seed_start": args.start,
                "seed_count": args.count,
                "hz": args.hz,
                "dwell_height_m": args.dwell_height,
                "simulator_protocol": result["simulator_protocol"],
            },
            out=args.out / "profile.json",
        )
        return
    torch.set_num_threads(_TORCH_THREADS)
    model = PPO.load(args.checkpoint, device="cpu")
    approach_source = args.approach
    if approach_source is None and getattr(model, "terminal_approach_checkpoint", None):
        approach_source = BytesIO(model.terminal_approach_checkpoint)
    approach = PPO.load(approach_source, device="cpu") if approach_source else None
    if getattr(model, "terminal_specialist", False) and approach is None:
        parser.error("Le spécialiste exige le checkpoint du pilote d’approche.")
    handover = getattr(model, "terminal_handover", 4.0) if args.height is None else args.height
    if not np.isfinite(handover) or handover <= 0:
        parser.error("La hauteur de relais doit être positive.")
    auto = getattr(model, "terminal_auto_cut", True) if args.motor is None else args.motor == "auto"
    seeds = CONTRACT_SEEDS if args.split == "contract" else range(5200, 5260)
    contract_v2 = args.contract_version == "v2"
    rcs_available = args.phase >= (2 if contract_v2 else 4)
    if args.no_rcs and not rcs_available:
        parser.error("Le RCS est indisponible pour cette phase et cette version du contrat.")
    if (args.physics == "suspended" and not contract_v2) or (contract_v2 and args.physics == "actuators"):
        parser.error("Le contrat v2 permet la scène de référence avec ou sans suspension.")
    if contract_v2 and args.landing_rules == "mathis":
        parser.error("Le contrat v2 exige quatre contacts effectifs sur le pont.")
    if args.batch_size is not None and args.batch_size < 1:
        parser.error("La taille du lot de vols doit être positive.")
    rate = args.hz or getattr(model, "terminal_hz", 10)
    mathis_landing = (
        getattr(model, "mathis_landing", False) and not contract_v2
        if args.landing_rules is None
        else args.landing_rules == "mathis"
    )
    rows, _ = flights(
        model,
        seeds,
        args.phase,
        auto,
        approach=approach,
        handover=handover,
        control_hz=rate,
        use_rcs=not args.no_rcs,
        mathis_landing=mathis_landing,
        batch_size=args.batch_size or (1 if args.split == "contract" else EVALUATION_BATCH_SIZE),
        physics=args.physics,
        contract_v2=contract_v2,
    )
    report = {
        "checkpoint": str(args.checkpoint),
        "approach": str(args.approach) if args.approach else ("intégré" if approach else None),
        "phase": args.phase,
        "split": args.split,
        "auto_cut": auto,
        "hz": rate,
        "rcs_enabled": rcs_available and not args.no_rcs,
        "simulator_protocol": "contract-v2" if contract_v2 else "pre-contract-v2",
        "landing_rules": "mathis" if mathis_landing else "contract",
        "physics": args.physics,
        "handover_height_m": handover if approach is not None else None,
        **summarise(rows),
    }
    if contract_v2 and args.phase >= 3:
        report["heave_amplitude_m"] = HEAVE_AMPLITUDE
        report["wave_tilt_deg_per_axis"] = V2_WAVE_TILT_DEG
    if args.split == "contract":
        report["validated"] = report["success_rate"] >= THRESHOLDS[args.phase]
    result = {"summary": report, "flights": rows}
    write_json(args.out, result)
    print(json.dumps(report, indent=2))
    run_suffix = f"-v2-{args.physics}" if contract_v2 else ""
    track_evaluation(
        f"{args.checkpoint.stem}-terminal-p{args.phase}-{args.split}{run_suffix}",
        result,
        algorithm="ppo",
        mode=args.wandb,
        out=args.out,
        config={
            key: report[key]
            for key in (
                "checkpoint",
                "approach",
                "phase",
                "split",
                "auto_cut",
                "hz",
                "rcs_enabled",
                "landing_rules",
                "physics",
                "handover_height_m",
                "simulator_protocol",
                "heave_amplitude_m",
                "wave_tilt_deg_per_axis",
            )
            if key in report
        },
    )


if __name__ == "__main__":
    main()
