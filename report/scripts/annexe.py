# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Annexe A : les campagnes retenues (experiences.toml), une ligne par configuration, résumée sur ses graines.

    uv run scripts/annexe.py      → generated/annexe-experiences.tex

Lit generated/runs.json (voir telecharger.py) : pas d'accès à W&B nécessaire.
"""

from commun import GENERE, campagnes, ecartees, latex, moyenne

ENTETE = r"""\begingroup\small\setlength{\tabcolsep}{4pt}
\begin{longtable}{@{}>{\raggedright\arraybackslash\leftskip=1em}p{0.34\textwidth}rrrrrrr@{}}
\toprule
Configuration & Phase & Graines & Réussite & Précision & Allumages & Carburant & Durée \\
 & & & {\color{gris}\%} & {\color{gris}m} & & {\color{gris}kg} & {\color{gris}min} \\
\midrule
\endhead
\bottomrule
\endfoot
"""
# une ligne qui occupe toute la largeur du tableau (titre ou réponse d'une campagne)
LIGNE = r"\multicolumn{{8}}{{@{{}}p{{\textwidth}}@{{}}}}{{{}}}"


def main() -> None:
    lignes = [ENTETE]
    total = 0
    for c in campagnes():
        lignes.append(
            LIGNE.format(rf"\textbf{{\campagne{{{latex(c.nom)}}}}} · {latex(c.question)}") + r" \\*"
        )
        for conf in c.configurations:
            total += len(conf.runs)
            phase = str(conf.phase) if conf.phase is not None else "—"
            cellules = [
                latex(conf.etiquette),
                phase,
                str(len(conf.runs)),
                moyenne(conf.valeurs("contract/success_rate", 100)),
                moyenne(conf.valeurs("contract/precision_median_m"), 2),
                moyenne(conf.valeurs("contract/ignitions_mean"), 1),
                moyenne(conf.valeurs("contract/fuel_remaining_mean_kg"), 1),
                moyenne(conf.valeurs("train/minutes")),
            ]
            lignes.append(" & ".join(cellules) + r" \\*")
        lignes.append(LIGNE.format(rf"\leftskip=1em\color{{gris}}\emph{{{latex(c.reponse)}}}") + r" \\")
        lignes.append(r"\addlinespace[6pt]")
    lignes.append(r"\end{longtable}")
    lignes.append(r"\endgroup")

    lignes.append(r"\paragraph{Campagnes écartées.}")
    lignes.append(r"\begin{itemize}")
    for motif, n in ecartees():
        lignes.append(rf"  \item {latex(motif)} ({n} runs)")
    lignes.append(r"\end{itemize}")

    sortie = GENERE / "annexe-experiences.tex"
    sortie.write_text(
        "% Généré par scripts/annexe.py : ne pas modifier à la main.\n" + "\n".join(lignes) + "\n",
        encoding="utf-8",
    )
    print(f"{total} runs retenus → {sortie.name}")


if __name__ == "__main__":
    main()
