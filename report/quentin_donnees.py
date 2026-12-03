# /// script
# requires-python = ">=3.12"
# dependencies = ["wandb>=0.18", "matplotlib>=3.8"]
# ///
"""Exporte les sources de la section 05b. Usage : uv run report/quentin_donnees.py."""

import csv
import json
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import matplotlib

matplotlib.use("Agg")

PROJECT = "quentin-bouchot-cpe-lyon-formation-continue/rocket-landing-rl"
OUTPUT = Path(__file__).parent / "generated"
CURVES = {
    "sac-direct": ("55rlm633", "curriculum.json"),
    "ppo-approche": ("zanr29or", "development.json"),
    "ppo-specialiste": ("dt9gg00a", "development.json"),
}
RESIDUAL = {
    "pilote": ("rp-all/pilot-p4.json", ""),
    "sac-residuel": ("p4-transfer/sac-p4.json", "ebsdxe0i"),
    "ppo-residuel": ("p4-transfer/ppo-p4.json", "5zcdkboa"),
}
RELAY_PHASES = ["y3xw77va", "b34vbj23", "s1u7fyb6", "bpkd869i", "t09y558h"]
SAC_COMPARISONS = {
    "4fq4gmoy": ("sparse", 0),
    "mwxirkzw": ("sparse", 1),
    "cm5d5393": ("progress", 0),
    "88fndylx": ("progress", 1),
}


def run_json(api, run_id, filename, directory):
    run = api.run(f"{PROJECT}/{run_id}")
    target = directory / run_id
    target.mkdir(exist_ok=True)
    with run.file(filename).download(root=str(target), replace=True):
        return json.loads((target / filename).read_text(encoding="utf-8"))


def write_csv(name, fields, rows):
    with (OUTPUT / f"quentin-{name}.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def export_inventory(api):
    config_keys = (
        "algo",
        "phase",
        "seed",
        "reward",
        "steps",
        "steps_requested",
        "n_envs",
        "learning_rate",
        "batch_size",
        "n_steps",
        "n_epochs",
        "gamma",
        "gae_lambda",
        "ent_coef",
        "clip_range",
        "target_kl",
        "policy_kwargs",
    )
    rows = []
    for run in api.runs(PROJECT, filters={"group": "quentin"}, order="+created_at", per_page=100, lazy=False):
        config = run.config
        summary = dict(run.summary)
        rows.append(
            {
                "run_wandb": run.id,
                "nom": run.name,
                "type": run.job_type or "entrainement-historique",
                "etat": run.state,
                "historique_visible": "quentin-training" in run.tags,
                "configuration": json.dumps({key: config[key] for key in config_keys if key in config}),
                "metriques": json.dumps(
                    {
                        key: value
                        for key, value in summary.items()
                        if not key.startswith("_") and type(value) in (int, float, bool)
                    }
                ),
            }
        )
    write_csv("inventaire", list(rows[0]), rows)


def export_sac_comparisons(api, directory):
    rows = []
    for run_id, (reward, seed) in SAC_COMPARISONS.items():
        report = run_json(api, run_id, "comparison.json", directory)
        for difficulty in ("0.0", "0.1", "0.2"):
            result = report[difficulty]
            rows.append(
                {
                    "run_wandb": run_id,
                    "recompense": reward,
                    "graine": seed,
                    "difficulte": difficulty,
                    "episodes": result["episodes"],
                    "poses": result["outcomes"].get("landed", 0),
                    "precision_mediane_m": result["precision_median_m"],
                }
            )
    write_csv("sac-difficultes-fixes", list(rows[0]), rows)


def export_curves(series, checkpoints):
    from matplotlib import pyplot as plt
    from matplotlib.ticker import FuncFormatter, PercentFormatter

    metrics = [
        "success_rate",
        "episodes",
        "difficulty",
        "precision_median_m",
        "impact_speed_mean_m_s",
        "impact_tilt_mean_deg",
        "fuel_remaining_mean_kg",
    ]
    write_csv(
        "courbes",
        ["serie", "run_wandb", "fichier_wandb", "decisions", *metrics],
        (
            {
                "serie": name,
                "run_wandb": CURVES[name][0],
                "fichier_wandb": CURVES[name][1],
                "decisions": row["steps"],
                **{metric: row.get(metric) for metric in metrics},
            }
            for name, rows in series.items()
            for row in rows
        ),
    )
    fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.45), sharey=True, layout="constrained")
    styles = [
        ("sac-direct", "SAC direct", "#A45B16"),
        ("ppo-approche", "PPO d’approche", "#256184"),
        ("ppo-specialiste", "PPO spécialiste", "#387255"),
    ]
    for axis, (key, title, color) in zip(axes, styles, strict=True):
        rows = series[key]
        axis.plot(
            [row["steps"] / 1000 for row in rows],
            [row["success_rate"] for row in rows],
            marker="o",
            markersize=3,
            linewidth=1.5,
            color=color,
        )
        if key in checkpoints:
            axis.axvline(checkpoints[key] / 1000, color="#555555", linestyle=":", linewidth=1.2)
        if key == "sac-direct":
            first_higher_level = next(row for row in rows if row["difficulty"] > rows[0]["difficulty"])
            step = first_higher_level["steps"] / 1000
            axis.axvline(step, color="#777777", linestyle=":", linewidth=1.2)
            axis.text(step + 0.1, 0.25, "Difficulté 0,1", fontsize=8, color="#555555")
        axis.set(title=title, xlabel="Décisions (milliers)", ylim=(-0.04, 1.04))
        axis.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}".replace(".", ",")))
        axis.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        axis.grid(axis="y", alpha=0.22)
        axis.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Taux de réussite")
    fig.savefig(OUTPUT / "fig-quentin-progression.pdf", metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def export_results(api, directory):
    reports = api.artifact(f"{PROJECT}/quentin-experiment-reports:v0")
    archive = Path(reports.download(root=str(directory / "archives"))) / "quentin-experiment-reports.zip"
    rows = []
    with ZipFile(archive) as source:
        for name, (entry, training_run) in RESIDUAL.items():
            report = json.loads(source.read(entry))
            episodes = report["episodes"]
            assert report["phase"] == 4 and [episode["seed"] for episode in episodes] == list(
                range(10000, 10100)
            )
            rows.append(
                {
                    "politique": name,
                    "phase": 4,
                    "protocole": "historique du résiduel",
                    "source_wandb": f"quentin-experiment-reports:v0:{entry}",
                    "entrainement_wandb": training_run,
                    "episodes": report["episode_count"],
                    "poses": report["landed"],
                    "precision_mediane_m": report["median_distance_m"],
                    "vitesse_contact_m_s": report["mean_impact_speed_m_s"],
                    "carburant_restant_kg": mean(
                        episode["fuel_remaining_kg"] for episode in episodes if episode["outcome"] == "landed"
                    ),
                    "allumages_moyens": None,
                }
            )

    runs = [
        ("relais-2m-rcs", phase, run_id, "zanr29or + dt9gg00a") for phase, run_id in enumerate(RELAY_PHASES)
    ]
    runs.append(("approche-seule", 4, "otxxrqsf", "zanr29or"))
    for policy, phase, run_id, training in runs:
        summary = api.run(f"{PROJECT}/{run_id}").summary
        assert summary["evaluation/phase"] == phase
        episodes = summary["evaluation/episodes"]
        rows.append(
            {
                "politique": policy,
                "phase": phase,
                "protocole": "contrat v2, pieds amortis",
                "source_wandb": run_id,
                "entrainement_wandb": training,
                "episodes": episodes,
                "poses": round(episodes * summary["evaluation/success_rate"]),
                "precision_mediane_m": summary["evaluation/precision_median_m"],
                "vitesse_contact_m_s": summary["evaluation/impact_speed_mean_m_s"],
                "carburant_restant_kg": summary.get("evaluation/fuel_remaining_mean_kg"),
                "allumages_moyens": summary.get("evaluation/ignitions_mean"),
            }
        )

    write_csv("resultats", list(rows[0]), rows)


def main():
    import wandb

    api = wandb.Api(timeout=90)
    OUTPUT.mkdir(exist_ok=True)
    with TemporaryDirectory(prefix="rapport-quentin-", ignore_cleanup_errors=True) as temp:
        directory = Path(temp)
        series = {
            name: run_json(api, run_id, filename, directory) for name, (run_id, filename) in CURVES.items()
        }
        checkpoints = {
            name: run_json(api, CURVES[name][0], "best_development.json", directory)["steps"]
            for name in ("ppo-approche", "ppo-specialiste")
        }
        export_results(api, directory)
        export_sac_comparisons(api, directory)
        export_curves(series, checkpoints)
        export_inventory(api)


if __name__ == "__main__":
    main()
