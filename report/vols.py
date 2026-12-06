"""Figure de la partie de Mathis (section 5.3) : poussée et altitude pendant un même vol du contrat.

    uv run python report/vols.py

Trois pilotes sur le même départ, en phase 2 : le modèle qui rallume (étape 13), le modèle final à un seul
allumage et le PD à un seul allumage. Sortie : figures/vol-allumages.pdf.
"""

from dataclasses import replace
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from rocket_mathis.env import EnvConfig, RocketLandingEnv  # noqa: E402
from rocket_mathis.evaluation.policies import load_policy, make_policy, policy_config  # noqa: E402
from rocket_mathis.sim.engine import T_MAX  # noqa: E402

ICI = Path(__file__).resolve().parent
MODELES = ICI.parent / "players" / "mathis" / "models"
GRAINE = 10_000  # premier vol du contrat
ACCENT, GRIS, BLEU = "#E8741E", "#6B7280", "#3B6EA8"


def vol(pilote: str, un_allumage: bool) -> dict:
    config = replace(EnvConfig(phase=2), single_burn=un_allumage)
    if pilote.endswith(".zip"):
        config = policy_config(pilote, config)
        politique = load_policy(pilote, config)
    else:
        politique = make_policy(pilote, config)
    env = RocketLandingEnv(config=config)
    obs, _ = env.reset(seed=GRAINE)
    t, poussee, altitude = [0.0], [0.0], [env.measure().rel_pos[2]]
    while True:
        obs, _, fini, tronque, info = env.step(politique(obs))
        t.append(t[-1] + config.control_dt)
        poussee.append(100 * np.linalg.norm(env.engine.ctrl[:3]) / T_MAX)
        altitude.append(env.measure().rel_pos[2])
        if fini or tronque:
            break
    env.close()
    return {"t": t, "poussee": poussee, "altitude": altitude, "info": info}


def main() -> None:
    pilotes = [
        ("Modèle qui rallume", str(MODELES / "ppo-separe-phase2.zip"), False, BLEU, "-"),
        ("Modèle final, un seul allumage", str(MODELES / "ppo-final-phase2.zip"), True, ACCENT, "-"),
        ("PD à un seul allumage", "burn", True, GRIS, "--"),
    ]
    plt.rcParams.update(
        {"font.family": "serif", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
         "axes.grid": True, "grid.color": "#E5E7EB", "axes.axisbelow": True, "savefig.bbox": "tight"}
    )  # fmt: skip
    fig, axes = plt.subplots(3, 1, figsize=(6.3, 3.6), sharex=True, sharey=True)
    for ax, (nom, pilote, un, couleur, _) in zip(axes, pilotes, strict=True):
        v = vol(pilote, un)
        i = v["info"]
        n = i["ignitions"]
        resume = f"{n} allumage{'s' if n > 1 else ''} · {i['fuel_remaining']:.1f} kg restants".replace(
            ".", ","
        )
        print(nom, resume, i["outcome"])
        ax.fill_between(v["t"], v["poussee"], step="post", color=couleur, alpha=0.25, linewidth=0)
        ax.step(v["t"], v["poussee"], where="post", color=couleur, linewidth=1.0)
        contact = i["touchdown_time"]
        ax.axvline(contact, color="#111827", linewidth=0.8)
        ax.text(contact + 0.1, 80, "contact", fontsize=7, color="#111827")
        ax.axhline(60, color=GRIS, linewidth=0.6, linestyle=":")
        ax.text(
            0.02, 1.02, nom, transform=ax.transAxes, fontsize=8.5, color=couleur, weight="bold", va="bottom"
        )
        ax.text(0.99, 1.02, resume, transform=ax.transAxes, fontsize=8, color=GRIS, ha="right", va="bottom")
        ax.set_ylim(0, 105)
        ax.set_yticks([0, 60, 100])
    axes[1].set_ylabel("poussée (% du maximum)")
    axes[-1].set_xlabel("temps depuis le départ (s) · pointillés : poussée minimale, moteur allumé")
    axes[-1].set_xlim(0, 11)
    fig.tight_layout(h_pad=1.2)
    fig.savefig(ICI / "figures" / "vol-allumages.pdf", metadata={"CreationDate": None})
    plt.close(fig)


if __name__ == "__main__":
    main()
