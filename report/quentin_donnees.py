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


def export_curves(series):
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


def plot_experiments(series, checkpoints, results):
    from matplotlib import pyplot as plt
    from matplotlib.ticker import PercentFormatter

    fig, (sac, residual, relay) = plt.subplots(1, 3, figsize=(7.2, 2.55), sharey=True, layout="constrained")
    for axis in (sac, residual, relay):
        axis.set_ylim(0, 1.105)
        axis.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1])
        axis.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        axis.grid(axis="y", alpha=0.22, zorder=0)
        axis.set_axisbelow(True)
        axis.spines[["top", "right"]].set_visible(False)

    curriculum = series["sac-direct"]
    sac.plot(
        [row["steps"] / 1000 for row in curriculum],
        [row["success_rate"] for row in curriculum],
        color="#A45B16",
        marker="o",
        markersize=3,
        linewidth=1.5,
    )
    step = next(row["steps"] for row in curriculum if row["difficulty"] > curriculum[0]["difficulty"])
    sac.axvline(step / 1000, color="#777777", linestyle=":", linewidth=1.2)
    sac.text(step / 1000 + 0.1, 0.24, "Difficulté 0,1", fontsize=8, color="#555555")
    sac.set(title="SAC direct", xlabel="Décisions (milliers)", ylabel="Taux de réussite")

    policies = ("pilote", "sac-residuel", "ppo-residuel")
    by_policy = {row["politique"]: row for row in results if row["politique"] in policies}
    rates = [by_policy[name]["poses"] / by_policy[name]["episodes"] for name in policies]
    bars = residual.bar(range(3), rates, width=0.62, color=["#82878C", "#A45B16", "#256184"])
    residual.bar_label(bars, labels=[f"{rate:.0%}" for rate in rates], padding=3, fontsize=9)
    residual.set_xticks(range(3), ["Pilote\nseul", "Pilote\n+ SAC", "Pilote\n+ PPO"], fontsize=8)
    residual.set(title="RL résiduel", xlabel="Phase 4 · 100 vols par variante")

    for key, label, color, marker in (
        ("ppo-approche", "Approche", "#256184", "o"),
        ("ppo-specialiste", "Spécialiste", "#387255", "s"),
    ):
        rows = series[key]
        budget = rows[-1]["steps"]
        selected = next(row for row in rows if row["steps"] == checkpoints[key])
        relay.plot(
            [row["steps"] / budget for row in rows],
            [row["success_rate"] for row in rows],
            color=color,
            linestyle="-" if key == "ppo-approche" else "--",
            marker=marker,
            markersize=2.8,
            linewidth=1.5,
            label=label,
        )
        relay.plot(
            selected["steps"] / budget,
            selected["success_rate"],
            marker=marker,
            markerfacecolor="white",
            markeredgecolor=color,
            markeredgewidth=1.4,
            markersize=5.5,
            linestyle="none",
        )
    relay.set(title="Relais PPO grouped", xlabel="Budget de chaque agent")
    relay.set_xticks([0, 0.5, 1])
    relay.xaxis.set_major_formatter(PercentFormatter(1))
    relay.legend(loc="lower right", fontsize=8, frameon=False)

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
    return rows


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
        results = export_results(api, directory)
        export_sac_comparisons(api, directory)
        export_curves(series)
        plot_experiments(series, checkpoints, results)
        export_inventory(api)


if __name__ == "__main__":
    main()
