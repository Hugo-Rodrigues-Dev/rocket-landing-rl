"""Figure de la section 7 : où échoue le modèle final, sur les vols jamais vus des phases 2 à 4.

    uv run python report/echecs.py

Rejoue le modèle final (un seul allumage) sur 500 vols par phase, graines 30 000 à 30 499.
Place chaque départ selon son décalage au pont et son altitude, coloré selon l'issue.
Sortie : figures/echecs-departs.pdf et un résumé des échecs dans le terminal.
"""

from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from rocket_mathis.env import EnvConfig, RocketLandingEnv  # noqa: E402
from rocket_mathis.evaluation.evaluate import BATCH, play  # noqa: E402
from rocket_mathis.evaluation.policies import load_policy, policy_config  # noqa: E402

ICI = Path(__file__).resolve().parent
MODELE = str(ICI.parent / "players" / "mathis" / "models" / "ppo-final-phase2.zip")
GRAINES = range(30_000, 30_500)
# Les réglages d'entraînement du modèle final, comme à la sélection.
REGLAGES = [
    "single_burn=true",
    "reward.w_quick=10",
    "reward.w_settle=10",
    "reward.w_touch=30",
    "observation=v1",
]
NOMS = {
    "hard_landing": "atterrissage dur",
    "water": "à l'eau",
    "crash": "crash",
    "out_of_bounds": "hors zone",
    "timeout": "temps écoulé",
}


def vols(phase: int) -> list[dict]:
    config = policy_config(MODELE, EnvConfig(phase=phase).with_overrides(REGLAGES))
    envs = [RocketLandingEnv(config=config) for _ in range(BATCH)]
    issues = play(load_policy(MODELE, config), envs, GRAINES)
    resultats = []
    for graine, (_, info) in zip(GRAINES, issues, strict=True):
        envs[0].reset(seed=graine)
        depart = envs[0].measure()
        resultats.append(
            {
                "phase": phase,
                "decalage": float(np.hypot(*depart.rel_pos[:2])),
                "altitude": float(depart.rel_pos[2]),
                "issue": info["outcome"],
                "carburant": info.get("fuel_remaining", 0.0),
            }
        )
    for env in envs:
        env.close()
    return resultats


def main() -> None:
    tous = [v for phase in (2, 3, 4) for v in vols(phase)]
    echecs = [v for v in tous if v["issue"] != "landed"]
    for phase in (2, 3, 4):
        n = sum(v["phase"] == phase and v["issue"] == "landed" for v in tous)
        print(f"phase {phase} : {n}/500 posées")
    print("échecs :", dict(Counter(NOMS.get(v["issue"], v["issue"]) for v in echecs)))
    print("décalage des échecs :", sorted(round(v["decalage"], 1) for v in echecs))
    print("altitude des échecs :", sorted(round(v["altitude"], 1) for v in echecs))
    print("carburant des échecs :", sorted(round(v["carburant"], 1) for v in echecs))
    reussis = [v for v in tous if v["issue"] == "landed"]
    print("décalage médian, réussis / échecs :", np.median([v["decalage"] for v in reussis]),
          np.median([v["decalage"] for v in echecs]))  # fmt: skip

    zone = [v for v in tous if v["decalage"] >= 27 and v["altitude"] <= 95]
    ratees = sum(v["issue"] != "landed" for v in zone)
    print(f"zone décalage ≥ 27 m et altitude ≤ 95 m : {len(zone)} vols, {ratees} échecs ;",
          f"ailleurs : {len(tous) - len(zone)} vols, {len(echecs) - ratees} échecs")  # fmt: skip
    print("à sec :", sum(v["carburant"] < 0.5 for v in echecs), "sur", len(echecs))

    plt.rcParams.update(
        {"font.family": "serif", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
         "axes.grid": True, "grid.color": "#E5E7EB", "axes.axisbelow": True, "savefig.bbox": "tight"}
    )  # fmt: skip
    fig, ax = plt.subplots(figsize=(6.3, 2.9))
    ax.scatter([v["decalage"] for v in reussis], [v["altitude"] for v in reussis], s=5, color="#2E9E5B",
               alpha=0.35, linewidths=0, label=f"posée ({len(reussis)} vols)")  # fmt: skip
    ax.scatter([v["decalage"] for v in echecs], [v["altitude"] for v in echecs], s=26, color="#D23C32",
               marker="x", linewidths=1.2, label=f"échec ({len(echecs)} vols)")  # fmt: skip
    ax.axvspan(27, 31, ymax=(95 - 78) / (122 - 78), color="#D23C32", alpha=0.07, linewidth=0)
    ax.set_ylim(78, 122)
    ax.set_xlabel("décalage horizontal au départ (m)")
    ax.set_ylabel("altitude au départ (m)")
    ax.set_xlim(0, 31)
    ax.legend(loc="upper left", fontsize=8, frameon=False, bbox_to_anchor=(0, 1.15), ncol=2)
    fig.savefig(ICI / "figures" / "echecs-departs.pdf", metadata={"CreationDate": None})
    plt.close(fig)


if __name__ == "__main__":
    main()
