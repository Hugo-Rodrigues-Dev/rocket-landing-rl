"""Les choix de la finale, avec des règles fixées avant de voir les résultats.

    uv run python -m rocket_mathis.experiments.selection config            # après « observation »
    uv run python -m rocket_mathis.experiments.selection model finale-v2   # après la finale

1. La configuration (`config`) : parmi les candidats (suites.CANDIDATES), sur leurs 4 graines au
   contrat de phase 2,
   - la meilleure réussite moyenne ;
   - à moins de 2 points de la meilleure, la plus régulière (la plus mauvaise graine la plus haute) ;
   - à égalité, la plus simple, dans l'ordre de CANDIDATES (v2 avec le bruit standard d'abord).
2. Le modèle final (`model`) : chaque graine de la finale rejouée sur 500 vols jamais vus
   (graines 30 000 à 30 499, ni à l'entraînement ni au contrat), dans toutes les phases où il vole
   (phases 2, 3 et 4 pour un modèle de phase 2, phases 0 et 1 pour un modèle de phase 0) ; on garde
   la meilleure réussite moyenne. Le contrat (graines 10 000 à 10 099) ne sert qu'au score final.

Résultats dans runs/campagnes/<suite>/ : selection.md, selection.json et les modèles retenus.
"""

import argparse
import json
import shutil
import statistics
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from rocket_mathis.experiments.runner import Run, plan
from rocket_mathis.experiments.suites import CANDIDATES
from rocket_mathis.experiments.system import RUNS_DIR, keep_awake

TOLERANCE = 0.02  # 2 points de réussite : sous l'écart d'une graine à l'autre
SELECTION_START, SELECTION_FLIGHTS = 30_000, 500
CONTRACT_SEEDS = (10_000, 10_100)


def flown_phases(trained: int) -> tuple[int, ...]:
    """Les phases où vole un modèle : la sienne et les suivantes de même action (0 et 1 : 3 actions
    sans carburant ; 2 à 4 : 6 actions, carburant)."""
    return (0, 1) if trained < 2 else tuple(range(trained, 5))


# où lire les résultats de chaque candidat (préfixe des runs, graines 0 à 3)
RESULTS = {name: f"observation-{name}" for name in CANDIDATES} | {"v1": "vent-calme"}


def _success(run_dir: Path) -> float | None:
    path = run_dir / "evaluation.json"
    return json.loads(path.read_text(encoding="utf-8"))["success_rate"] if path.exists() else None


def choose_config(runs_dir: Path = RUNS_DIR) -> tuple[str, list[dict]]:
    """La configuration de la finale, et le tableau qui justifie le choix."""
    rows = []
    for name in CANDIDATES:
        scores = [
            s for seed in range(4) if (s := _success(runs_dir / f"{RESULTS[name]}-s{seed}")) is not None
        ]
        if len(scores) >= 2:  # une seule graine ne dit rien
            rows.append(
                {"candidat": name, "graines": scores, "moyenne": statistics.mean(scores), "pire": min(scores)}
            )
    if not rows:
        raise SystemExit("aucun candidat n'a au moins 2 graines terminées")
    best = max(row["moyenne"] for row in rows)
    close = [row for row in rows if row["moyenne"] >= best - TOLERANCE - 1e-9]
    worst = max(row["pire"] for row in close)
    chosen = next(row for row in close if row["pire"] == worst)  # ordre de CANDIDATES : le plus simple
    return chosen["candidat"], rows


def _set_args(args: tuple[str, ...]) -> list[str]:
    """Les `--set` d'une configuration de suite (les réglages de l'environnement)."""
    values, inside = [], False
    for token in args:
        if token.startswith("--"):
            inside = token == "--set"
        elif inside:
            values.append(token)
    return values


def _evaluate(job: tuple[str, int, tuple[str, ...], tuple[int, ...]]) -> dict:
    """Un modèle dans une phase : mesures du contrat sur les graines données (un processus)."""
    import torch

    torch.set_num_threads(1)
    from rocket_mathis.env import EnvConfig
    from rocket_mathis.evaluation.evaluate import evaluate
    from rocket_mathis.evaluation.policies import load_policy, policy_config

    path, phase, overrides, seeds = job
    config = policy_config(path, EnvConfig(phase=phase).with_overrides(list(overrides)))
    return evaluate(load_policy(path, config), config, range(*seeds), batch=True)


def _measures(result: dict) -> dict:
    keys = ("success_rate", "precision_median_m", "impact_speed_mean", "flight_time_mean_s")
    keys += ("settle_time_mean_s", "fuel_remaining_mean_kg", "ignitions_mean")
    return {k: result.get(k) for k in keys} | {"outcomes": result["outcomes"]}


def choose_models(suite: str, workers: int = 8, flights: int = SELECTION_FLIGHTS) -> dict:
    """Pour chaque phase d'entraînement de la suite, la graine retenue et ses scores."""
    runs = [run for run in plan(suite, None, 1.0) if (run.run_dir / "best_model.zip").exists()]
    if not runs:
        raise SystemExit(f"{suite} : aucun modèle terminé")

    def jobs(run: Run, seeds: tuple[int, int]) -> list:
        path, overrides = str(run.run_dir / "best_model.zip"), tuple(_set_args(run.config.args))
        return [(path, phase, overrides, seeds) for phase in flown_phases(run.config.phase)]

    with keep_awake(), ProcessPoolExecutor(workers) as pool:
        unseen = (SELECTION_START, SELECTION_START + flights)
        selection = {run.name: list(pool.map(_evaluate, jobs(run, unseen))) for run in runs}
        report = {}
        for trained in sorted({run.config.phase for run in runs}, reverse=True):
            candidates = [run for run in runs if run.config.phase == trained]
            scores = {
                run.name: [r["success_rate"] for r in selection[run.name]] for run in candidates
            }  # une réussite par phase
            winner = max(
                candidates, key=lambda run: (statistics.mean(scores[run.name]), scores[run.name][-1])
            )
            contract = list(pool.map(_evaluate, jobs(winner, CONTRACT_SEEDS)))
            target = RUNS_DIR / "campagnes" / suite / f"modele-final-phase{trained}.zip"
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(winner.run_dir / "best_model.zip", target)
            report[f"phase{trained}"] = {
                "phases": list(flown_phases(trained)),
                "vols_de_selection": flights,
                "selection": scores,
                "retenu": winner.name,
                "modele": str(target),
                "contrat": dict(zip(map(str, flown_phases(trained)), map(_measures, contract), strict=True)),
            }
    return report


REPORT_COLUMNS = (
    ("precision_median_m", "{:.2f} m"),
    ("impact_speed_mean", "{:.2f} m/s"),
    ("flight_time_mean_s", "{:.1f} s"),
    ("settle_time_mean_s", "{:.2f} s"),
    ("fuel_remaining_mean_kg", "{:.1f} kg"),
    ("ignitions_mean", "{:.1f}"),
)


def _value(measures: dict, key: str, fmt: str) -> str:
    value = measures.get(key)
    return fmt.format(value).replace(".", ",") if value is not None else "—"


def _pct(x: float) -> str:
    return f"{x:.1%}".replace(".", ",")


def write_config_report(name: str, rows: list[dict]) -> None:
    out = RUNS_DIR / "campagnes" / "observation"
    out.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Choix de la configuration de la finale",
        "",
        "Règle : meilleure moyenne ; à moins de 2 points, la plus mauvaise graine la plus haute ;",
        "puis la plus simple.",
        "",
        "| Candidat | Graines (contrat, phase 2) | Moyenne | Pire graine |",
        "|---|---|---|---|",
    ]
    for row in rows:
        mark = " ← retenu" if row["candidat"] == name else ""
        graines = ", ".join(_pct(s) for s in row["graines"])
        lines.append(
            f"| {row['candidat']}{mark} | {graines} | {_pct(row['moyenne'])} | {_pct(row['pire'])} |"
        )
    (out / "choix.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out / "choix.json").write_text(
        json.dumps({"retenu": name, "candidats": rows}, indent=2), encoding="utf-8"
    )


def write_model_report(suite: str, report: dict) -> Path:
    out = RUNS_DIR / "campagnes" / suite
    lines = [f"# Modèle final ({suite})", ""]
    for trained, part in report.items():
        phases = part["phases"]
        lines += [
            f"## Entraîné en {trained.replace('phase', 'phase ')}",
            "",
            f"Sélection sur {part['vols_de_selection']} vols jamais vus par phase (graines 30 000 et plus) :",
            "",
            "| Graine | " + " | ".join(f"Phase {p}" for p in phases) + " | Moyenne |",
            "|" + "---|" * (len(phases) + 2),
        ]
        for run, scores in part["selection"].items():
            mark = " ← retenu" if run == part["retenu"] else ""
            cells = " | ".join(_pct(s) for s in scores)
            lines.append(f"| {run}{mark} | {cells} | {_pct(statistics.mean(scores))} |")
        lines += [
            "",
            f"Contrat (100 vols, graines 10 000 à 10 099), `{Path(part['modele']).name}` :",
            "",
            "| Phase | Réussite | Précision | Contact | Vol | Stabilisation | Carburant | Allumages "
            "| Échecs |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
        for phase, m in part["contrat"].items():
            failures = {k: v for k, v in m["outcomes"].items() if k != "landed"}
            cells = [_value(m, key, fmt) for key, fmt in REPORT_COLUMNS]
            lines.append(f"| {phase} | {_pct(m['success_rate'])} | {' | '.join(cells)} | {failures or '—'} |")
        lines.append("")
    (out / "selection.md").write_text("\n".join(lines), encoding="utf-8")
    (out / "selection.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return out / "selection.md"


def main():
    parser = argparse.ArgumentParser(description="Choix de la finale (règles fixées à l'avance)")
    sub = parser.add_subparsers(dest="what", required=True)
    sub.add_parser("config", help="la configuration de la finale, d'après « observation »")
    model = sub.add_parser("model", help="le modèle final, d'après une suite finale-…")
    model.add_argument("suite")
    model.add_argument("--workers", type=int, default=8)
    model.add_argument("--flights", type=int, default=SELECTION_FLIGHTS, help="vols de sélection par phase")
    args = parser.parse_args()
    if args.what == "config":
        name, rows = choose_config()
        write_config_report(name, rows)
        for row in rows:
            print(f"{row['candidat']:12s} {_pct(row['moyenne'])}  pire {_pct(row['pire'])}  {row['graines']}")
        print(name)  # dernière ligne : le candidat retenu (lu par finale.ps1)
    else:
        report = choose_models(args.suite, args.workers, args.flights)
        print(write_model_report(args.suite, report).read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
