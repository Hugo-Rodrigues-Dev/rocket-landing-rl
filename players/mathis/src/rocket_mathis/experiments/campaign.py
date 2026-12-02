"""Campagnes d'expériences : plusieurs graines, ablations et algorithmes, en une commande.

    uv run python -m rocket_mathis.experiments.campaign phase3-jambes --jobs 4 --n-envs 8
    uv run python -m rocket_mathis.experiments.campaign nuit --dry-run     # runs prévus, sans lancer
    uv run python -m rocket_mathis.experiments.campaign nuit --summary     # tableau des résultats
    uv run python -m rocket_mathis.experiments.campaign principal --seeds 0 --steps-scale 0.01   # essai

Les suites sont dans suites.py. Chaque run est un `rocket_mathis.rl.train` dans son propre
processus, nommé <suite>-<config>-s<graine> ; un run terminé est sauté. Après l'entraînement en
phase 0, le meilleur modèle est aussi évalué en phase 1. Pendant la campagne, l'ordinateur ne se met
pas en veille (sans changer ses réglages).

Sorties dans runs/ (ignoré par git) : un dossier par run, les journaux dans runs/campagnes/<suite>/,
et le résumé dans runs/campagnes/<suite>/resume.md et .csv.

Les runs parallèles écrivent dans MLflow par un serveur local que la campagne démarre elle-même
(SQLite ne supporte pas bien plusieurs écrivains), sauf si MLFLOW_TRACKING_URI pointe déjà vers
un serveur (DagsHub, voir common/README.md).
"""

import argparse
import os

from rocket_mathis.experiments.runner import label, launch, plan
from rocket_mathis.experiments.suites import SUITES
from rocket_mathis.experiments.summary import summarize
from rocket_mathis.experiments.system import RUNS_DIR


def main():
    parser = argparse.ArgumentParser(description="Campagnes d'expériences")
    parser.add_argument("suite", choices=list(SUITES))
    parser.add_argument(
        "--jobs", type=int, default=max(1, (os.cpu_count() or 4) // 5), help="runs en parallèle"
    )
    parser.add_argument("--n-envs", type=int, default=4, help="environnements par run PPO")
    parser.add_argument("--seeds", type=int, nargs="+", default=None, help="restreindre les graines")
    parser.add_argument("--steps-scale", type=float, default=1.0, help="multiplie les pas (essais rapides)")
    parser.add_argument("--dry-run", action="store_true", help="afficher les runs sans les lancer")
    parser.add_argument("--summary", action="store_true", help="seulement le tableau des résultats")
    args = parser.parse_args()

    runs = plan(args.suite, args.seeds, args.steps_scale)
    log_dir = RUNS_DIR / "campagnes" / label(args.suite, args.steps_scale)
    if args.dry_run:
        for run in runs:
            state = "fait" if (run.run_dir / "evaluation.json").exists() else "à faire"
            print(f"{run.name:40s} {state:8s} {' '.join(run.command(args.n_envs)[2:])}")
        return
    if not args.summary:
        launch(runs, args.jobs, args.n_envs, log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    print(summarize(args.suite, runs, log_dir))
    print(f"\nRésumé : {log_dir / 'resume.md'}")


if __name__ == "__main__":
    main()
