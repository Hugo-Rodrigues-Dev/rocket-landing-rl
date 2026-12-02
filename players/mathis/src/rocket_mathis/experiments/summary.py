"""Résumé d'une campagne : moyenne ± écart-type sur les graines, en Markdown et en CSV.

Chaque run laisse dans son dossier evaluation.json (contrat), run.json (durée, pas pour atteindre
le contrat) et, après une phase 0, evaluation-phase1.json. Les runs d'avant run.json se lisent
encore dans leur journal.
"""

import csv
import json
import re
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
    "phase1": ("Phase 1", "{:.0%}"),
    "steps_to_contract": ("Pas pour atteindre le contrat", "{:,.0f}"),
    "minutes": ("Durée (min)", "{:.0f}"),
}
NOTE = "Moyenne ± écart-type sur les graines ; (k/n) : valeur disponible pour k graines sur n.\n"


def _json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


@dataclass
class RunResult:
    """Les mesures d'un run terminé (None : non disponible)."""

    config: str
    seed: int
    values: dict[str, float | None]

    @classmethod
    def load(cls, run: Run, log_dir: Path) -> "RunResult | None":
        evaluation = _json(run.run_dir / "evaluation.json")
        if not evaluation:
            return None  # pas encore fini
        info = _json(run.run_dir / "run.json") or _from_log(log_dir / f"{run.name}.log")
        values = {
            "contract": evaluation["success_rate"],
            "precision": evaluation["precision_median_m"],
            "impact": evaluation["impact_speed_mean"],
            "ignitions": evaluation.get("ignitions_mean"),
            "fuel": evaluation.get("fuel_remaining_mean_kg"),
            "phase1": _json(run.run_dir / "evaluation-phase1.json").get("success_rate"),
            "steps_to_contract": info.get("steps_to_contract"),
            "minutes": info.get("minutes"),
        }
        return cls(run.config.name, run.seed, values)


def _from_log(log: Path) -> dict:
    """Runs d'avant run.json : durée et pas pour atteindre le contrat, lus dans le journal."""
    text = log.read_text(encoding="utf-8", errors="replace") if log.exists() else ""
    steps = re.search(r"difficulté → 1\.0 \(pas ([\d,\s ]+)\)", text)
    minutes = re.search(r"terminé en ([\d.]+) min", text)
    return {
        "steps_to_contract": float(re.sub(r"\D", "", steps.group(1))) if steps else None,
        "minutes": float(minutes.group(1)) if minutes else None,
    }


@dataclass
class ConfigSummary:
    """Une configuration de la suite, sur toutes ses graines terminées."""

    config: str
    seeds: list[int] = field(default_factory=list)
    values: dict[str, list[float]] = field(default_factory=dict)

    def add(self, result: RunResult) -> None:
        self.seeds.append(result.seed)
        for key, value in result.values.items():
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
        result = RunResult.load(run, log_dir)
        if result:
            configs.setdefault(result.config, ConfigSummary(result.config)).add(result)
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
