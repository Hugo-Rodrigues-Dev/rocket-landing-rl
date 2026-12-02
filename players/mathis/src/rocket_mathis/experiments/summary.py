"""Résumé d'une campagne : moyenne ± écart-type sur les graines, en Markdown et en CSV."""

import csv
import json
import re
import statistics
from dataclasses import dataclass, field
from pathlib import Path

from rocket_mathis.experiments.runner import Run


@dataclass
class Result:
    config: str
    seeds: list[int] = field(default_factory=list)
    values: dict[str, list[float]] = field(default_factory=dict)

    def add(self, key: str, value) -> None:
        if value is not None:
            self.values.setdefault(key, []).append(float(value))


COLUMNS = {  # clé → (titre, format)
    "contract": ("Contrat", "{:.0%}"),
    "precision": ("Précision (m)", "{:.2f}"),
    "impact": ("Vitesse au contact (m/s)", "{:.2f}"),
    "ignitions": ("Allumages", "{:.1f}"),
    "fuel": ("Carburant restant (kg)", "{:.1f}"),
    "phase1": ("Phase 1", "{:.0%}"),
    "steps_to_contract": ("Pas pour atteindre le contrat", "{:,.0f}"),
    "minutes": ("Durée (min)", "{:.0f}"),
}


def _read(log: Path) -> str:
    return log.read_text(encoding="utf-8", errors="replace") if log.exists() else ""


def steps_to_contract(log: Path) -> float | None:
    """Pas d'entraînement au passage à la difficulté 1 (curriculum), d'après le journal."""
    match = re.search(r"difficulté → 1\.0 \(pas ([\d,\s ]+)\)", _read(log))
    return float(re.sub(r"\D", "", match.group(1))) if match else None


def summarize(suite: str, runs: list[Run], log_dir: Path) -> str:
    results: dict[str, Result] = {}
    for run in runs:
        evaluation = run.run_dir / "evaluation.json"
        if not evaluation.exists():
            continue
        r = results.setdefault(run.config.name, Result(run.config.name))
        r.seeds.append(run.seed)
        e0 = json.loads(evaluation.read_text(encoding="utf-8"))
        r.add("contract", e0["success_rate"])
        r.add("precision", e0["precision_median_m"])
        r.add("impact", e0["impact_speed_mean"])
        r.add("ignitions", e0.get("ignitions_mean"))
        r.add("fuel", e0.get("fuel_remaining_mean_kg"))
        phase1 = run.run_dir / "evaluation-phase1.json"
        if phase1.exists():
            r.add("phase1", json.loads(phase1.read_text(encoding="utf-8"))["success_rate"])
        r.add("steps_to_contract", steps_to_contract(log_dir / f"{run.name}.log"))
        minutes = re.search(r"terminé en ([\d.]+) min", _read(log_dir / f"{run.name}.log"))
        r.add("minutes", minutes.group(1) if minutes else None)

    def cell(r: Result, key: str) -> str:
        values = r.values.get(key, [])
        if not values:
            return "—"
        fmt = COLUMNS[key][1]
        text = fmt.format(statistics.mean(values)).replace(",", " ")
        if len(values) > 1:
            text += " ± " + fmt.format(statistics.stdev(values)).replace(",", " ")
        return text if len(values) == len(r.seeds) else f"{text} ({len(values)}/{len(r.seeds)})"

    header = ["Configuration", "Graines", *(title for title, _ in COLUMNS.values())]
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    rows = []
    for r in results.values():
        cells = [cell(r, key) for key in COLUMNS]
        lines.append(f"| {r.config} | {len(r.seeds)} | " + " | ".join(cells) + " |")
        rows.append([r.config, len(r.seeds), *cells])
    table = "\n".join(lines)
    with open(log_dir / "resume.csv", "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([header, *rows])
    note = "Moyenne ± écart-type sur les graines ; (k/n) : valeur disponible pour k graines sur n.\n"
    (log_dir / "resume.md").write_text(f"# Campagne {suite}\n\n{table}\n\n{note}", encoding="utf-8")
    return table
