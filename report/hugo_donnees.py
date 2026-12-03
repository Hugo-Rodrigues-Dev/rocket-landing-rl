"""Exporte les courbes de développement des reprises directes de Hugo."""

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, PercentFormatter

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = Path(__file__).resolve().parent / "generated"
SERIES = (
    ("PPO - phase 0", "nuit-ppo-20261128-233203", 1_146_880, 95),
    ("SAC - phase 0", "nuit-sac-20261129-230215/phase-0", 8_445_952, 95),
    ("PPO - phase 1", "nuit-ppo-20261129-230053/phase-1", 11_845_632, 90),
    ("TRPO - phase 1", "nuit-trpo-20261129-230056/phase-1", 5_611_520, 90),
)


def main():
    OUTPUT.mkdir(exist_ok=True)
    plt.rcParams.update({"font.size": 9, "font.family": "DejaVu Sans"})
    fig, axes = plt.subplots(2, 2, figsize=(6.3, 3.9), layout="constrained")
    rows = []
    for axis, (title, folder, checkpoint, threshold) in zip(axes.flat, SERIES, strict=True):
        source = ROOT / "players/hugo/runs" / folder / "history.json"
        history = json.loads(source.read_text(encoding="utf-8-sig"))
        points = [entry for entry in history if entry.get("development_landed") is not None]
        assert points and all(entry["episode_count"] == 20 for entry in points)
        steps = [entry["steps"] / 1e6 for entry in points]
        scores = [entry["development_landed"] / 20 for entry in points]
        if title == "PPO - phase 0":
            selected = next(i for i, entry in enumerate(points) if entry["steps"] == checkpoint)
            axis.plot(steps, scores, color="#aaaaaa", linewidth=0.9, marker="o", markersize=3)
            axis.plot(
                steps[: selected + 1],
                scores[: selected + 1],
                color="#c66b29",
                linewidth=1.2,
                marker="o",
                markersize=3,
            )
            axis.annotate(
                "Modèle retenu",
                xy=(steps[selected], scores[selected]),
                xytext=(0.24, 0.79),
                textcoords="axes fraction",
                fontsize=8,
                arrowprops={"arrowstyle": "->", "color": "#555555", "linewidth": 0.7},
            )
        else:
            axis.plot(steps, scores, color="#c66b29", linewidth=0.9)
        axis.axhline(threshold / 100, color="#999999", linestyle=":", linewidth=0.8)
        axis.axvline(checkpoint / 1e6, color="#555555", linestyle="--", linewidth=0.8)
        axis.set(title=title, ylim=(-0.03, 1.04), xlabel="Décisions (millions)")
        axis.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        axis.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}".replace(".", ",")))
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(axis="y", alpha=0.18)
        rows.extend(
            {
                "serie": title,
                "decisions": entry["steps"],
                "poses": entry["development_landed"],
                "episodes": 20,
                "source": str(source.relative_to(ROOT)).replace("\\", "/"),
            }
            for entry in points
        )
    for axis in axes[:, 0]:
        axis.set_ylabel("Poses en développement")
    fig.savefig(OUTPUT / "fig-hugo-progression.pdf", metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)
    with (OUTPUT / "hugo-courbes.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
