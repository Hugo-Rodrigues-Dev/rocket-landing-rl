"""Surveille un entraînement PPO de phase 1 et valide une sauvegarde stable."""

import argparse
import json
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from time import sleep
from zipfile import BadZipFile

import torch
from stable_baselines3 import PPO

from rocket_hugo.simulation.phases import OFFICIAL_SEEDS, PHASES
from rocket_hugo.training.direct_curriculum import LEVELS
from rocket_hugo.training.train_direct import evaluate_model
from rocket_hugo.training.train_direct import main as train_direct

CHECK_COUNT = 3
PHASE = PHASES[1]
MIN_DEVELOPMENT = (PHASE.success_threshold * len(PHASE.development_seeds) + 99) // 100


# Ne compte que les scores du lot complet à 80–120 m, jamais les contrôles du palier courant.
def _recent_checks(history):
    return [entry for entry in history if "development_landed" in entry][-CHECK_COUNT:]


# Charge une copie en mémoire afin de valider et conserver exactement les mêmes poids.
def _validate_candidate(run):
    try:
        snapshot = (run / "best-full.zip").read_bytes()
    except (FileNotFoundError, PermissionError):
        return None
    identifier = sha256(snapshot).hexdigest()
    directory = run / "validation-phase1"
    directory.mkdir(exist_ok=True)
    report_path = directory / f"{identifier[:16]}.json"
    model_path = report_path.with_suffix(".zip")
    try:
        cached = json.loads(report_path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        cached = {}
    if cached.get("sha256") == identifier:
        if cached["landed"] < PHASE.success_threshold:
            return None
        if model_path.is_file():
            return model_path

    try:
        model = PPO.load(BytesIO(snapshot), device="cpu")
    except ValueError as error:
        # Le fichier peut être remplacé pendant la lecture. Le prochain contrôle réessaiera.
        if isinstance(error.__cause__, BadZipFile):
            return None
        raise
    print(f"Test officiel de phase 1 sur {len(OFFICIAL_SEEDS)} départs.", flush=True)
    report = evaluate_model(model, len(LEVELS) - 1, OFFICIAL_SEEDS, phase=1)
    score = report["landed"]
    if score >= PHASE.success_threshold:
        model_path.write_bytes(snapshot)
    report.update(phase=1, model_steps=model.num_timesteps, sha256=identifier)
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Résultat officiel : {score}/{len(OFFICIAL_SEEDS)}. Rapport : {report_path}", flush=True)
    return model_path if score >= PHASE.success_threshold else None


# Suit les contrôles déjà produits par l'entraînement, sans piloter le processus de phase 1.
def watch(run, *, once=False):
    last_checks = None
    while True:
        try:
            history = json.loads((run / "history.json").read_text(encoding="utf-8"))
        except (FileNotFoundError, PermissionError, json.JSONDecodeError):
            history = []
        checks = _recent_checks(history)
        if checks != last_checks:
            scores = ", ".join(
                f"{entry['development_landed']}/{len(PHASE.development_seeds)}" for entry in checks
            )
            print(f"Départs complets (80–120 m) : {scores or 'en attente'}.", flush=True)
            last_checks = checks
        if len(checks) == CHECK_COUNT and all(
            entry["development_landed"] >= MIN_DEVELOPMENT for entry in checks
        ):
            validated = _validate_candidate(run)
            if validated:
                print(f"Phase 1 validée. Modèle conservé : {validated}", flush=True)
                return validated
        if once:
            return None
        sleep(30)


# Permet de s'arrêter après la validation ou de transmettre le modèle au lanceur de phase 2.
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path, help="Dossier de l'entraînement PPO en phase 1.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--once", action="store_true", help="Inspecte l'état actuel sans attendre le prochain contrôle."
    )
    mode.add_argument("--phase2-out", type=Path, help="Lance la phase 2 dans ce dossier après validation.")
    args = parser.parse_args()
    try:
        config = json.loads((args.run / "run.json").read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        parser.error("--run doit contenir le run.json de l'entraînement.")
    monitor_full = config.get("high_starts") or config.get("cone_guidance")
    if config.get("algo") != "ppo" or config.get("phase") != 1 or not monitor_full:
        parser.error("--run doit désigner un PPO direct de phase 1 avec contrôles des départs complets.")
    if args.phase2_out is not None and args.phase2_out.exists():
        parser.error("--phase2-out doit désigner un nouveau dossier.")

    torch.set_num_threads(1)
    print(
        f"Validation après {CHECK_COUNT} contrôles complets consécutifs à {MIN_DEVELOPMENT}/20 ou plus.",
        flush=True,
    )
    try:
        validated = watch(args.run, once=args.once)
    except KeyboardInterrupt:
        return
    if validated and args.phase2_out is not None:
        print("Démarrage de PPO en phase 2.", flush=True)
        curriculum = (
            ["--cone-guidance", "--level", "7"]
            if config.get("cone_guidance")
            else ["--braking", "--level", "2", "--high-starts"]
        )
        train_direct(
            [
                "--algo",
                "ppo",
                "--phase",
                "2",
                "--seed",
                str(config["seed"]),
                *curriculum,
                "--resume",
                str(validated),
                "--learning-rate",
                "0.00003",
                "--continuous",
                "--block",
                "8192",
                "--full-check-interval",
                "2",
                "--out",
                str(args.phase2_out),
                *(["--observe-deck-velocity"] if config.get("observe_deck_velocity") else []),
                *(
                    ["--gif-seed", str(PHASES[2].development_seeds.start)]
                    if config.get("gif_seed") is not None
                    else []
                ),
            ]
        )


if __name__ == "__main__":
    main()
