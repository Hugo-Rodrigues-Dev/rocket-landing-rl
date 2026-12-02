"""Retrouve les dossiers de résultats locaux par algorithme."""

import argparse
import json
import re
from pathlib import Path

ALGORITHMS = ("ppo", "sac", "td3", "tqc", "trpo")
RUNS_DIR = Path(__file__).resolve().parents[3] / "runs"
ALGORITHM_NAME = re.compile(r"(?<![a-z0-9])(" + "|".join(ALGORITHMS) + r")(?![a-z0-9])")


def run_algorithms(folder):
    names = set()
    for config in [folder / "run.json", *folder.glob("phase-*/run.json")]:
        if not config.is_file():
            continue
        try:
            data = json.loads(config.read_text(encoding="utf-8-sig"))
        except (OSError, ValueError):
            continue
        if isinstance(data, dict):
            algorithm = str(data.get("algo", data.get("algorithm", ""))).lower()
            if algorithm in ALGORITHMS:
                names.add(algorithm)
    return names or set(ALGORITHM_NAME.findall(folder.name.lower()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--algo", choices=ALGORITHMS, help="Filtrer les résultats par algorithme.")
    args = parser.parse_args()
    if not RUNS_DIR.is_dir():
        parser.exit(message="Aucun dossier de résultats local.\n")

    rows = []
    current = (folder for folder in RUNS_DIR.iterdir() if folder.is_dir() and folder.name != "_archives")
    archived = (folder for folder in RUNS_DIR.glob("_archives/diagnostics/*") if folder.is_dir())
    for folder in (*current, *archived):
        algorithms = run_algorithms(folder)
        if args.algo is None or args.algo in algorithms:
            label = "/".join(sorted(algorithms)).upper() or "—"
            rows.append((label, folder.relative_to(RUNS_DIR).as_posix()))

    for label, name in sorted(rows):
        print(f"{label:<12} players/hugo/runs/{name}")


if __name__ == "__main__":
    main()
