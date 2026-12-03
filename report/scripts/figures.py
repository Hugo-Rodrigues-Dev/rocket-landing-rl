# /// script
# requires-python = ">=3.11"
# dependencies = ["matplotlib>=3.8", "numpy>=1.26"]
# ///
"""Les figures du rapport, depuis generated/runs.json : même style partout, en PDF vectoriel.

    uv run scripts/figures.py            → toutes les figures dans generated/
    uv run scripts/figures.py reseaux    → une seule

Ajouter une figure : une fonction décorée par @figure("nom"), qui dessine sur la figure reçue.
"""

import sys
from collections.abc import Callable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from commun import GENERE, campagnes  # noqa: E402

# style : celui du document (couleurs de preamble.tex), sobre, lisible imprimé
ACCENT, BON, MAUVAIS, GRIS = "#E8741E", "#2E9E5B", "#D23C32", "#6B7280"
plt.rcParams.update(
    {
        "font.family": "serif",
        "font.size": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": GRIS,
        "axes.labelcolor": "#111827",
        "xtick.color": GRIS,
        "ytick.color": GRIS,
        "axes.grid": True,
        "grid.color": "#E5E7EB",
        "grid.linewidth": 0.6,
        "axes.axisbelow": True,
        "legend.frameon": False,
        "figure.dpi": 150,
        "savefig.bbox": "tight",
        "axes.formatter.use_locale": False,
    }
)
LARGEUR = 6.3  # pouces : la largeur du texte (A4, marges de 2,3 cm)

FIGURES: dict[str, Callable] = {}


def figure(nom: str, hauteur: float = 2.6):
    def enregistrer(dessin: Callable) -> Callable:
        FIGURES[nom] = lambda: _produire(nom, dessin, hauteur)
        return dessin

    return enregistrer


def _produire(nom: str, dessin: Callable, hauteur: float) -> None:
    fig, ax = plt.subplots(figsize=(LARGEUR, hauteur))
    dessin(fig, ax)
    fig.savefig(GENERE / f"fig-{nom}.pdf")
    plt.close(fig)
    print(f"fig-{nom}.pdf")


@figure("reseaux", hauteur=2.8)
def reseaux(fig, ax) -> None:
    """Ce qui fait apprendre PPO (phase 2, contrat) : une barre par configuration, un point par graine."""
    toutes = {c.nom: c for c in campagnes("mathis")}
    confs = [
        conf for nom in ("concepts", "combinee", "ablation-combinee") for conf in toutes[nom].configurations
    ]
    # la référence : les mêmes réglages sans aucun de ces changements (campagne « jambes », phase 2)
    reference = next(conf for conf in toutes["jambes"].configurations if conf.phase == 2)
    confs.append(reference)
    confs.sort(key=lambda conf: sum(conf.valeurs("contract/success_rate", 100)) / len(conf.runs))
    base = sum(reference.valeurs("contract/success_rate", 100)) / len(reference.runs)
    for i, conf in enumerate(confs):
        valeurs = conf.valeurs("contract/success_rate", 100)
        moyenne = sum(valeurs) / len(valeurs)
        couleur = GRIS if conf is reference else ACCENT if moyenne > base + 3 else "#D1D5DB"
        ax.barh(i, moyenne, color=couleur, height=0.6)
        ax.scatter(valeurs, [i] * len(valeurs), s=10, color="#111827", zorder=3)
    etiquettes = ["sans changement (référence)" if conf is reference else conf.etiquette for conf in confs]
    ax.set_yticks(range(len(confs)), etiquettes)
    ax.axvline(85, color=GRIS, linestyle="--", linewidth=0.8)
    ax.text(85.3, len(confs) - 0.4, "seuil de la phase 2", color=GRIS, fontsize=7)
    ax.set_xlim(60, 100)
    ax.set_xlabel("réussite au contrat, phase 2 (%), une barre par configuration, un point par graine")


def main() -> None:
    noms = sys.argv[1:] or list(FIGURES)
    for nom in noms:
        FIGURES[nom]()


if __name__ == "__main__":
    main()
