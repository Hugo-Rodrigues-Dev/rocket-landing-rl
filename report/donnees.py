# /// script
# requires-python = ">=3.11"
# dependencies = ["wandb>=0.18", "matplotlib>=3.8"]
# ///
"""Les données du rapport, depuis W&B : l'annexe A et les figures, dans generated/ (versionné).

    uv run report/donnees.py

À relancer seulement quand on a de nouvelles expériences. Les campagnes retenues sont dans experiences.toml.
"""

import re
import statistics
import tomllib
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ICI = Path(__file__).resolve().parent
SORTIE = ICI / "generated"
EXPERIENCES = tomllib.loads((ICI / "experiences.toml").read_text(encoding="utf-8"))
SUCCES = "contract/success_rate"


# ------------------------------------------------------------------------------------- runs et campagnes


def runs_termines() -> list[dict]:
    """Les runs du projet qui sont allés au bout, avec un score au contrat."""
    import wandb  # seulement ici : le reste du script n'en a pas besoin

    runs = []
    for run in wandb.Api(timeout=120).runs(EXPERIENCES["projet"]):
        if run.state == "finished" and SUCCES in run.summary:
            phase = (
                run.config.get("env", {}).get("phase") if isinstance(run.config.get("env"), dict) else None
            )
            runs.append({"nom": run.name, "groupe": run.group, "phase": phase, "mesures": dict(run.summary)})
    return runs


def sans_graine(nom: str) -> str:
    return re.sub(r"-s\d+$", "", nom)


def campagnes(runs: list[dict]) -> list[dict]:
    """Les campagnes retenues, chacune avec `configurations` : {étiquette : ses runs}."""
    resultat = []
    for c in EXPERIENCES["campagne"]:
        if "runs" in c:
            choisis = sorted(
                (r for r in runs if r["nom"] in c["runs"]), key=lambda r: c["runs"].index(r["nom"])
            )
        else:
            choisis = sorted((r for r in runs if r["nom"].startswith(c["prefixe"])), key=lambda r: r["nom"])
        configurations: dict[str, list[dict]] = {}
        for r in choisis:
            if r["groupe"] != c["groupe"]:
                continue
            cle = sans_graine(r["nom"]).removeprefix(c.get("prefixe", ""))
            configurations.setdefault(c.get("etiquettes", {}).get(cle, cle), []).append(r)
        resultat.append({**c, "configurations": configurations})
    return resultat


def valeurs(runs: list[dict], cle: str, echelle: float = 1.0) -> list[float]:
    return [r["mesures"][cle] * echelle for r in runs if isinstance(r["mesures"].get(cle), (int, float))]


# ------------------------------------------------------------------------------------- annexe A


def moyenne(v: list[float], decimales: int = 0) -> str:
    """« 92 ± 4 » sur plusieurs graines, « 92 » pour une seule, « — » sans valeur ; virgule décimale."""
    f = lambda x: f"{x:.{decimales}f}".replace(".", ",")  # noqa: E731
    if not v:
        return "—"
    return f(statistics.mean(v)) + (rf" \(\pm\) {f(statistics.stdev(v))}" if len(v) > 1 else "")


def latex(texte: str) -> str:
    for avant, apres in (("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("_", r"\_"), ("#", r"\#")):
        texte = texte.replace(avant, apres)
    return texte


def annexe(liste: list[dict], tous: list[dict]) -> None:
    ligne = r"\multicolumn{8}{@{}p{\textwidth}@{}}{%s} \\"
    t = [
        r"\begingroup\small\setlength{\tabcolsep}{4pt}",
        r"\begin{longtable}{@{}>{\raggedright\arraybackslash\leftskip=1em}p{0.34\textwidth}rrrrrrr@{}}",
        r"\toprule",
        r"Configuration & Phase & Graines & Réussite & Précision & Allumages & Carburant & Durée \\",
        r" & & & {\color{gris}\%} & {\color{gris}m} & & {\color{gris}kg} & {\color{gris}min} \\",
        r"\midrule \endhead \bottomrule \endfoot",
    ]
    for c in liste:
        t.append(ligne % rf"\textbf{{\texttt{{{latex(c['nom'])}}}}} · {latex(c['question'])}" + "*")
        for etiquette, runs in c["configurations"].items():
            phases = {r["phase"] for r in runs}
            cellules = [
                latex(etiquette),
                str(phases.pop()) if len(phases) == 1 else "—",
                str(len(runs)),
                moyenne(valeurs(runs, SUCCES, 100)),
                moyenne(valeurs(runs, "contract/precision_median_m"), 2),
                moyenne(valeurs(runs, "contract/ignitions_mean"), 1),
                moyenne(valeurs(runs, "contract/fuel_remaining_mean_kg"), 1),
                moyenne(valeurs(runs, "train/minutes")),
            ]
            t.append(" & ".join(cellules) + r" \\*")
        t.append(ligne % rf"\leftskip=1em\color{{gris}}\emph{{{latex(c['reponse'])}}}")
        t.append(r"\addlinespace[6pt]")
    t += [r"\end{longtable}", r"\endgroup", r"\paragraph{Campagnes écartées.}", r"\begin{itemize}"]
    for e in EXPERIENCES.get("ecartee", []):
        n = sum(r["nom"].startswith(e["prefixe"]) for r in tous)
        t.append(rf"  \item {latex(e['motif'])} ({n} entraînements)")
    t.append(r"\end{itemize}")
    (SORTIE / "annexe-experiences.tex").write_text(
        "% Généré par donnees.py.\n" + "\n".join(t) + "\n", encoding="utf-8"
    )


# ------------------------------------------------------------------------------------- figures

ACCENT, GRIS = "#E8741E", "#6B7280"
plt.rcParams.update(
    {"font.family": "serif", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
     "axes.grid": True, "grid.color": "#E5E7EB", "axes.axisbelow": True, "savefig.bbox": "tight"}
)  # fmt: skip


def figure_reseaux(liste: list[dict]) -> None:
    """Ce qui fait apprendre PPO (phase 2) : une barre par configuration, un point par graine."""
    par_nom = {c["nom"]: c for c in liste}
    confs = [
        (e, r)
        for n in ("concepts", "combinee", "ablation-combinee")
        for e, r in par_nom[n]["configurations"].items()
    ]
    reference = next(r for r in par_nom["jambes"]["configurations"].values() if r[0]["phase"] == 2)
    confs.append(("sans changement (référence)", reference))
    confs.sort(key=lambda c: statistics.mean(valeurs(c[1], SUCCES, 100)))
    base = statistics.mean(valeurs(reference, SUCCES, 100))
    fig, ax = plt.subplots(figsize=(6.3, 2.8))
    for i, (_, runs) in enumerate(confs):
        v = valeurs(runs, SUCCES, 100)
        couleur = GRIS if runs is reference else ACCENT if statistics.mean(v) > base + 3 else "#D1D5DB"
        ax.barh(i, statistics.mean(v), color=couleur, height=0.6)
        ax.scatter(v, [i] * len(v), s=10, color="#111827", zorder=3)
    ax.set_yticks(range(len(confs)), [e for e, _ in confs])
    ax.axvline(85, color=GRIS, linestyle="--", linewidth=0.8)
    ax.text(85.3, len(confs) - 0.4, "seuil de la phase 2", color=GRIS, fontsize=7)
    ax.set_xlim(60, 100)
    ax.set_xlabel("réussite au contrat, phase 2 (%), une barre par configuration, un point par graine")
    fig.savefig(SORTIE / "fig-reseaux.pdf", metadata={"CreationDate": None})  # sans date : stable dans git
    plt.close(fig)


if __name__ == "__main__":
    SORTIE.mkdir(exist_ok=True)
    tous = runs_termines()
    liste = campagnes(tous)
    annexe(liste, tous)
    figure_reseaux(liste)
    retenus = sum(len(r) for c in liste for r in c["configurations"].values())
    print(f"{retenus} runs retenus : annexe et figures → {SORTIE}")
