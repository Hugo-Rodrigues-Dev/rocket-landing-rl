# /// script
# requires-python = ">=3.11"
# dependencies = ["wandb>=0.18"]
# ///
"""Télécharge les runs W&B du projet de l'équipe dans generated/runs.json (versionné).

    uv run scripts/telecharger.py

Les autres scripts (annexe, figures) ne lisent que ce fichier : le rapport se régénère sans accès à W&B,
et on voit dans git ce qui a changé entre deux téléchargements. On garde, par run : nom, groupe, état,
quelques réglages et les mesures finales (contrat, durée).
"""

import json
import tomllib
from pathlib import Path

import wandb

ICI = Path(__file__).resolve().parent
SORTIE = ICI.parent / "generated" / "runs.json"
# mesures finales gardées (préfixes des clés du résumé W&B)
MESURES = ("contract/", "train/minutes", "time/total_timesteps")
REGLAGES = ("algo", "arch", "steps", "seed", "normalize_reward", "sde", "overrides")


def main() -> None:
    projet = tomllib.loads((ICI / "experiences.toml").read_text(encoding="utf-8"))["projet"]
    runs = []
    for run in wandb.Api(timeout=120).runs(projet):
        resume = {
            k: v for k, v in run.summary.items() if k.startswith(MESURES) and isinstance(v, (int, float))
        }
        reglages = {k: run.config.get(k) for k in REGLAGES if k in run.config}
        if isinstance(run.config.get("env"), dict):
            reglages["phase"] = run.config["env"].get("phase")
        runs.append(
            {"nom": run.name, "groupe": run.group, "etat": run.state, "reglages": reglages, "mesures": resume}
        )
    runs.sort(key=lambda r: (r["groupe"] or "", r["nom"]))
    SORTIE.parent.mkdir(exist_ok=True)
    SORTIE.write_text(json.dumps(runs, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"{len(runs)} runs → {SORTIE.relative_to(ICI.parent)}")


if __name__ == "__main__":
    main()
