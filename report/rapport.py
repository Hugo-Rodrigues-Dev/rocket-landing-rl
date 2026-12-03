# /// script
# requires-python = ">=3.11"
# dependencies = ["wandb>=0.18", "matplotlib>=3.8", "numpy>=1.26"]
# ///
"""Le rapport en une commande, identique sous Windows, macOS et Linux (depuis n'importe quel dossier) :

    uv run report/rapport.py              compile le PDF → report/build/rapport.pdf
    uv run report/rapport.py donnees      télécharge les runs W&B, régénère l'annexe A et les figures
    uv run report/rapport.py annexe       régénère l'annexe A (depuis generated/runs.json, sans W&B)
    uv run report/rapport.py figures      régénère les figures (idem)

La compilation demande tectonic (voir report/README.md).
"""

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

RAPPORT = Path(__file__).resolve().parent
sys.path.insert(0, str(RAPPORT / "scripts"))

INSTALLER = """tectonic n'est pas installé :
  Windows : scoop install tectonic   (ou l'archive Windows de https://github.com/tectonic-typesetting/tectonic/releases)
  macOS   : brew install tectonic
  Linux   : https://tectonic-typesetting.github.io/book/latest/installation/"""


def compiler() -> None:
    tectonic = shutil.which("tectonic")
    if not tectonic:
        sys.exit(INSTALLER)
    build = RAPPORT / "build"
    build.mkdir(exist_ok=True)
    subprocess.run([tectonic, "-X", "compile", "main.tex", "--outdir", "build"], cwd=RAPPORT, check=True)
    pdf = build / "rapport.pdf"
    (build / "main.pdf").replace(pdf)
    print(f"→ {pdf}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Compiler le rapport, ou régénérer ses données")
    parser.add_argument("commande", nargs="?", default="pdf", choices=["pdf", "donnees", "annexe", "figures"])
    commande = parser.parse_args().commande
    if commande == "pdf":
        compiler()
        return
    if commande == "donnees":
        from telecharger import telecharger

        telecharger()
    if commande in ("donnees", "annexe"):
        from annexe import generer

        generer()
    if commande in ("donnees", "figures"):
        from figures import generer

        generer()


if __name__ == "__main__":
    main()
