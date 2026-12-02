"""Résumé d'une campagne : moyenne ± écart-type sur les graines, en Markdown et en CSV.

Chaque run laisse dans son dossier evaluation.json (contrat), run.json (durée, pas pour atteindre
le contrat) et, après une phase 0, evaluation-phase1.json.
"""

import csv
import json
import statistics
from dataclasses import dataclass, field
from pathlib import Path

from rocket_mathis.experiments.runner import Run

# Colonnes du tableau : clé → (titre, format)
COLUMNS = {
    "contract": ("Contrat", "{:.0%}"),
    "precision": ("Précision (m)", "{:.2f}"),
    "impact": ("Vitesse au contact (m/s)", "{:.2f}"),
    "ignitions": ("Allumages", "{:.1f}"),
    "fuel": ("Carburant restant (kg)", "{:.1f}"),
    "flight_time": ("Durée du vol (s)", "{:.1f}"),
    "settle_time": ("Stabilisation (s)", "{:.2f}"),
    "phase1": ("Phase 1", "{:.0%}"),
    "steps_to_contract": ("Pas pour atteindre le contrat", "{:,.0f}"),
    "minutes": ("Durée (min)", "{:.0f}"),
}
NOTE = "Moyenne ± écart-type sur les graines ; (k/n) : valeur disponible pour k graines sur n.\n"


def _json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def run_values(run: Run) -> dict[str, float | None] | None:
    """Les mesures d'un run terminé (None : non disponible), ou None s'il n'est pas fini."""
    evaluation = _json(run.run_dir / "evaluation.json")
    if not evaluation:
        return None
    info = _json(run.run_dir / "run.json")
    return {
        "contract": evaluation["success_rate"],
        "precision": evaluation["precision_median_m"],
        "impact": evaluation["impact_speed_mean"],
        "ignitions": evaluation.get("ignitions_mean"),
        "fuel": evaluation.get("fuel_remaining_mean_kg"),
        "flight_time": evaluation.get("flight_time_mean_s"),
        "settle_time": evaluation.get("settle_time_mean_s"),
        "phase1": _json(run.run_dir / "evaluation-phase1.json").get("success_rate"),
        "steps_to_contract": info.get("steps_to_contract"),
        "minutes": info.get("minutes"),
    }


@dataclass
class ConfigSummary:
    """Une configuration de la suite, sur toutes ses graines terminées."""

    config: str
    seeds: list[int] = field(default_factory=list)
    values: dict[str, list[float]] = field(default_factory=dict)

    def add(self, seed: int, values: dict[str, float | None]) -> None:
        self.seeds.append(seed)
        for key, value in values.items():
            if value is not None:
                self.values.setdefault(key, []).append(float(value))

    def cell(self, key: str) -> str:
        values = self.values.get(key, [])
        if not values:
            return "—"
        fmt = COLUMNS[key][1]
        text = fmt.format(statistics.mean(values)).replace(",", " ")
        if len(values) > 1:
            text += " ± " + fmt.format(statistics.stdev(values)).replace(",", " ")
        return text if len(values) == len(self.seeds) else f"{text} ({len(values)}/{len(self.seeds)})"

    def row(self) -> list:
        return [self.config, len(self.seeds), *(self.cell(key) for key in COLUMNS)]


def summarize(suite: str, runs: list[Run], log_dir: Path) -> str:
    """Tableau de la suite (Markdown), écrit aussi dans log_dir/resume.md et resume.csv."""
    configs: dict[str, ConfigSummary] = {}
    for run in runs:
        values = run_values(run)
        if values:
            configs.setdefault(run.config.name, ConfigSummary(run.config.name)).add(run.seed, values)
    header = ["Configuration", "Graines", *(title for title, _ in COLUMNS.values())]
    rows = [summary.row() for summary in configs.values()]
    table = "\n".join(
        ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
        + ["| " + " | ".join(str(cell) for cell in row) + " |" for row in rows]
    )
    with open(log_dir / "resume.csv", "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([header, *rows])
    (log_dir / "resume.md").write_text(f"# Campagne {suite}\n\n{table}\n\n{NOTE}", encoding="utf-8")
    return table
