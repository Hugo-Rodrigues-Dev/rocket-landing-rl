"""Importe dans le projet W&B commun les mesures des entraînements directs déjà réalisés."""

import argparse
import re
from hashlib import sha256
from json import dumps, loads
from pathlib import Path

RUNS = Path(__file__).resolve().parents[2] / "runs"
ENTITY = "quentin-bouchot-cpe-lyon-formation-continue"
PROJECT = "rocket-landing-rl"
HOST = "https://api.forge.coreweave.com"
SOURCES = (
    ("nuit-ppo-20261128-233203", "official-p0-candidate.json", 1_146_880),
    ("nuit-sac-20261129-230215/phase-0", "official-8445952.json", 8_445_952),
    ("nuit-ppo-20261129-230053/phase-1", "official-11845632.json", 11_845_632),
    ("nuit-trpo-20261129-230056/phase-1", "official-5611520.json", 5_611_520),
    ("cone-smoke-p2-20261129-180457", "audit-official-phase2.json", None),
    ("td3-transition-acteur-lent-20261129-143123", "audit-official-phase0.json", None),
    ("essai-tqc-reprise-douce-1795963206232", "audit-official-phase0.json", None),
)
RESULT_FIELDS = (
    "episode_count",
    "landed",
    "median_distance_m",
    "mean_impact_speed_m_s",
    "mean_impact_tilt_deg",
    "mean_fuel_remaining_kg",
    "mean_ignitions",
    "deck_contacts",
)


def load_json(path):
    return loads(path.read_text(encoding="utf-8-sig"))


def scores(report, split):
    result = {f"{split}/{key}": report[key] for key in RESULT_FIELDS if report.get(key) is not None}
    result[f"{split}/success_rate"] = report["landed"] / report["episode_count"]
    result.update({f"{split}/outcomes/{key}": value for key, value in report["outcomes"].items()})
    return result


def export_run(runs, folder, report_name, evaluated_steps, *, historical=True):
    path = runs / folder
    saved_config = load_json(path / "run.json")
    history = load_json(path / "history.json")
    official = load_json(path / report_name)
    if official["episode_count"] != 100:
        raise ValueError(f"{folder}/{report_name} ne contient pas les 100 départs officiels.")
    if evaluated_steps is None:
        evaluated_steps = official.get("evaluated_steps")

    # L’entraîneur d’origine ne journalisait pas la phase 0.
    phase = saved_config.get("phase", 0)
    config = {key: value for key, value in saved_config.items() if isinstance(value, bool | int | float)}
    config.update(
        algorithm=saved_config["algo"],
        phase=phase,
        owner="hugo",
        control="direct",
        result_origin="historical_local" if historical else "local",
        campaign=folder,
        official_report=report_name,
        official_threshold=(0.95, 0.90, 0.85, 0.80, 0.75)[phase],
    )
    if phase == 2 and "rcs_enabled" not in config:
        config.update(fuel_initial_kg=80, rcs_enabled=False, protocol="phase2_historical")
    elif phase >= 3 and "suspended_feet" not in config:
        config.update(fuel_initial_kg=50, rcs_enabled=True, suspended_feet=False)

    points = {}
    for row in history:
        metrics = scores(row, "curriculum") | {
            "curriculum/level": row["level"],
            "curriculum/blend": row["blend"],
        }
        if "development_landed" in row:
            metrics["development/success_rate"] = row["development_landed"] / 20
        if "sac_alpha" in row:
            metrics["training/sac_alpha"] = row["sac_alpha"]
        points.setdefault(row["steps"], {}).update(metrics)
    for candidate in path.glob("official-*.json"):
        match = re.fullmatch(r"official-(\d+)\.json", candidate.name)
        if match:
            steps = int(match[1])
            points.setdefault(steps, {}).update(scores(load_json(candidate), "official"))
    if evaluated_steps is not None:
        points.setdefault(evaluated_steps, {}).update(scores(official, "official"))
    summary = scores(official, "official")
    if evaluated_steps is not None:
        summary["official/evaluated_steps"] = evaluated_steps
    return config, points, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=RUNS, help="Dossier des journaux de Hugo")
    parser.add_argument("--campaign", type=Path, help="Campagne PPO avec un dossier par phase évaluée")
    parser.add_argument("--publish", action="store_true", help="Envoie les mesures dans le projet W&B commun")
    args = parser.parse_args()
    if args.campaign:
        exports = [
            export_run(
                args.campaign.parent,
                f"{args.campaign.name}/{report.parent.name}",
                report.name,
                None,
                historical=False,
            )
            for report in sorted(args.campaign.glob("phase-*/official.json"))
        ]
        if not exports:
            parser.error("--campaign doit contenir au moins un dossier phase-*/official.json.")
    else:
        exports = [export_run(args.runs, *source) for source in SOURCES]
    for config, points, summary in exports:
        print(f"{config['campaign']} : {len(points)} contrôles, {summary['official/landed']}/100", flush=True)
    if not args.publish:
        return

    import wandb

    settings = wandb.Settings(
        base_url=HOST,
        disable_code=True,
        disable_git=True,
        x_disable_stats=True,
        x_disable_machine_info=True,
    )
    # Un identifiant par instantané permet de reprendre l’import sans créer de doublon.
    api = wandb.Api(overrides={"base_url": HOST}, timeout=15)
    api.project(PROJECT, entity=ENTITY)
    output = args.runs / "wandb-import"
    output.mkdir(exist_ok=True)
    for config, points, summary in exports:
        payload = dumps([config, points, summary], sort_keys=True).encode()
        run_id = "hugo-" + sha256(payload).hexdigest()[:16]
        title = f"P{config['phase']} {config['algorithm'].upper()} · {summary['official/landed']}/100"
        with wandb.init(
            entity=ENTITY,
            project=PROJECT,
            group="hugo",
            job_type="historical-evaluation" if not args.campaign else "evaluation",
            id=run_id,
            resume="allow",
            mode="online",
            name=f"Hugo · {title}",
            config=config,
            tags=["hugo", config["result_origin"], "direct", f"phase-{config['phase']}"],
            dir=output,
            settings=settings,
        ) as run:
            run.define_metric("decisions")
            for split in ("curriculum", "development", "official", "training"):
                run.define_metric(f"{split}/*", step_metric="decisions")
            for decisions, point in sorted(points.items())[run.step :]:
                run.log({"decisions": decisions, **point})
            run.summary.update(summary)
            print(run.url, flush=True)


if __name__ == "__main__":
    main()
