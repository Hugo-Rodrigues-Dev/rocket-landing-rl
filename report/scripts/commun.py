"""Outils partagés par annexe.py et figures.py : runs téléchargés, campagnes retenues, agrégats, formats."""

import json
import re
import statistics
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

ICI = Path(__file__).resolve().parent
RAPPORT = ICI.parent
GENERE = RAPPORT / "generated"
SUCCES = "contract/success_rate"


def charger_runs() -> list[dict]:
    """Les runs terminés qui ont un score au contrat (generated/runs.json, voir telecharger.py)."""
    runs = json.loads((GENERE / "runs.json").read_text(encoding="utf-8"))
    return [r for r in runs if r["etat"] == "finished" and SUCCES in r["mesures"]]


def charger_experiences() -> dict:
    return tomllib.loads((ICI / "experiences.toml").read_text(encoding="utf-8"))


def base(nom: str) -> str:
    """Nom d'un run sans sa graine : « concepts-reseau-large-s1 » → « concepts-reseau-large »."""
    return re.sub(r"-s\d+$", "", nom)


@dataclass
class Configuration:
    """Une configuration d'une campagne, et ses runs (une graine chacun)."""

    etiquette: str
    runs: list[dict] = field(default_factory=list)

    def valeurs(self, cle: str, echelle: float = 1.0) -> list[float]:
        return [r["mesures"][cle] * echelle for r in self.runs if cle in r["mesures"]]

    @property
    def phase(self) -> int | None:
        phases = {r["reglages"].get("phase") for r in self.runs}
        return phases.pop() if len(phases) == 1 else None


@dataclass
class Campagne:
    nom: str
    question: str
    reponse: str
    configurations: list[Configuration]


def etiquette(campagne: dict, run: dict) -> str:
    """Nom lisible d'une configuration : `etiquettes` de la campagne, sinon le nom sans préfixe ni graine."""
    cle = base(run["nom"])
    if "prefixe" in campagne:
        cle = cle[len(campagne["prefixe"]) :]
    return campagne.get("etiquettes", {}).get(cle, cle)


def campagnes(groupe: str | None = None) -> list[Campagne]:
    """Les campagnes retenues (experiences.toml), avec leurs runs, dans l'ordre du fichier."""
    runs = charger_runs()
    resultat = []
    for c in charger_experiences().get("campagne", []):
        if groupe and c["groupe"] != groupe:
            continue
        candidats = [r for r in runs if r["groupe"] == c["groupe"]]
        if "runs" in c:
            ordre = {nom: i for i, nom in enumerate(c["runs"])}
            choisis = sorted((r for r in candidats if r["nom"] in ordre), key=lambda r: ordre[r["nom"]])
        else:
            choisis = [r for r in candidats if r["nom"].startswith(c["prefixe"])]
        configurations: dict[str, Configuration] = {}
        for r in choisis:
            nom = etiquette(c, r)
            configurations.setdefault(nom, Configuration(nom)).runs.append(r)
        resultat.append(Campagne(c["nom"], c["question"], c["reponse"], list(configurations.values())))
    return resultat


def ecartees() -> list[tuple[str, int]]:
    """Les campagnes écartées : motif, et nombre de runs concernés dans W&B (terminés ou non)."""
    runs = json.loads((GENERE / "runs.json").read_text(encoding="utf-8"))
    return [
        (e["motif"], sum(r["nom"].startswith(e["prefixe"]) for r in runs))
        for e in charger_experiences().get("ecartee", [])
    ]


# ------------------------------------------------------------------------------------------------ formats


def nombre(x: float, decimales: int = 0) -> str:
    """À la française : virgule décimale."""
    return f"{x:.{decimales}f}".replace(".", ",")


def moyenne(valeurs: list[float], decimales: int = 0) -> str:
    """« 92 ± 4 » sur plusieurs graines, « 92 » pour une seule, « — » sans valeur."""
    if not valeurs:
        return "—"
    texte = nombre(statistics.mean(valeurs), decimales)
    if len(valeurs) > 1:
        texte += r" \(\pm\) " + nombre(statistics.stdev(valeurs), decimales)
    return texte


def latex(texte: str) -> str:
    """Échappe les caractères spéciaux de LaTeX dans un texte libre."""
    remplacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }
    return "".join(remplacements.get(ch, ch) for ch in texte)
