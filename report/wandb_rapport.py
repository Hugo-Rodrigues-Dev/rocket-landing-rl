# /// script
# requires-python = ">=3.11"
# dependencies = ["wandb>=0.18", "wandb-workspaces>=0.1"]
# ///
"""Le rapport Weights & Biases du projet, construit depuis experiences.toml et le texte de l'article.

    WANDB_BASE_URL=https://api.forge.coreweave.com uv run report/wandb_rapport.py

met à jour le rapport publié (RAPPORT) ; son lien de partage, dans l'article, reste valable. --nouveau crée à
la
place un brouillon séparé, pour essayer des changements sans toucher au rapport publié.

La partie de Mathis (PARTIE_MATHIS) suit le format de celles de Hugo et de Quentin : quatre questions, chacune
avec une courbe d'apprentissage et la réussite au contrat, en moyenne ± écart-type entre graines. Les
parties de
Hugo et de Quentin sont reprises telles quelles du rapport de Quentin (SOURCE_EQUIPE). Le texte résume
l'article :
le modifier ici quand l'article change, puis relancer.
"""

import re
import sys
import tomllib
from pathlib import Path

import wandb_workspaces.reports.v2 as wr

import wandb

ICI = Path(__file__).resolve().parent
EXPERIENCES = tomllib.loads((ICI / "experiences.toml").read_text(encoding="utf-8"))
ENTITE, PROJET = EXPERIENCES["projet"].split("/")
SOURCE_EQUIPE = (
    f"https://forge.coreweave.com/{ENTITE}/{PROJET}/reports/x--VmlldzoxODQxMzU1NQ"  # rapport de Quentin
)
RAPPORT = (
    f"https://forge.coreweave.com/{ENTITE}/{PROJET}/reports/Rapport--VmlldzoxODQxNTA4OQ"  # celui-ci, publié
)
DEPOT = "https://github.com/Hugo-Rodrigues-Dev/rocket-landing-rl"
LIENS = [
    ("Code source", DEPOT),
    ("Article (sources LaTeX)", f"{DEPOT}/tree/main/report"),
    ("Démo 3D", "https://rocket-landing.mathislambert.fr"),
]

# La partie de Mathis, au même format que celles de Hugo et de Quentin : quatre questions, un groupe de
# graphiques chacune. Une question réunit des configurations de plusieurs campagnes de experiences.toml :
# (campagne, None) les prend toutes ; (campagne, {étiquette: nouveau nom}) seulement celles-là, renommées.
PARTIE_MATHIS = [
    (
        "Le coût du carburant dans la récompense (phase 2)",
        [("phase2-carburant", None), ("phase2-graines", {"1 par kg": "1 par kg, 4 graines"})],
        "Sans coût, l'agent gaspille ; avec un coût fort, il n'ose plus allumer. 1 par kg donne 96 % "
        "sur une graine, mais 84 % ± 9 sur quatre : la première graine était favorable.",
    ),
    (
        "Ce qui fait apprendre PPO (phase 2)",
        [
            ("jambes", {"phase 2 depuis zéro": "référence"}),
            ("concepts", {"critique séparé": "critique séparé", "réseau large": "réseau large",
                          "retours normalisés": "retours normalisés"}),
            ("combinee", None),
        ],
        "Partant de 90 % ± 4, le critique séparé, le réseau large et les retours normalisés montent "
        "chacun vers 98 à 99,5 %. Les trois ensemble font 98 % ± 1 : plus régulier, pas meilleur. "
        "L'ablation montre que le réseau large ne sert à rien et ralentit l'entraînement de 40 à 55 "
        "%.",
    ),
    (
        "Les vagues : entraîner dedans ou transférer ? (phase 3)",
        [
            ("phase3-direct", {"vagues du contrat d'emblée": "entraîné dans les vagues"}),
            ("phase3-transfert", None),
            ("jambes", {"phase 3, repris du modèle de phase 2": "repris, pont à ±2,1° et jambes amorties"}),
        ],
        "Entraîné d'emblée dans les vagues, l'agent plafonne vers 17 %. Repris du modèle de phase 2, "
        "il oublie (de 71 % à environ 40 %). Avec le pont à ±2,1° et des jambes amorties, le "
        "transfert n'apporte toujours rien : le meilleur modèle reste celui de phase 2, rejoué tel "
        "quel (91 %).",
    ),
    (
        "Un seul allumage (phase 2)",
        [("un-allumage", None), ("derniere", None)],
        "Le moteur ne s'allume qu'une fois, comme sur un Falcon 9 : 86 % ± 10, puis 91 % ± 2 avec des"
        " bonus d'efficacité, et 92 % ± 2 sur 8 graines avec un bruit réduit sur la poussée. Le "
        "modèle final en est issu (section 6).",
    ),
]  # fmt: skip


_vers_modele = wr.BarPlot._to_model


def _barres_vers_modele(self):
    """wandb-workspaces écrit la mesure d'un diagramme en barres « summary_metrics.<clé> », que ce serveur W&B
    ne
    reconnaît pas (« Select runs that logged… ») ; l'interface, elle, écrit la clé seule. Vaut aussi pour les
    diagrammes repris du rapport de Quentin."""
    modele = _vers_modele(self)
    modele.config.metrics = [m.removeprefix("summary_metrics.") for m in modele.config.metrics]
    return modele


wr.BarPlot._to_model = _barres_vers_modele


# ------------------------------------------------------------------------------------- les runs retenus


def runs_du_projet() -> list:
    return [
        r
        for r in wandb.Api(timeout=120).runs(f"{ENTITE}/{PROJET}", filters={"group": "mathis"})
        if r.state == "finished" and "contract/success_rate" in r.summary
    ]


def configurations(campagne: dict, runs: list) -> dict[str, list]:
    """{étiquette : runs}, comme donnees.py (même sélection que l'annexe A)."""
    if "runs" in campagne:
        choisis = sorted(
            (r for r in runs if r.name in campagne["runs"]), key=lambda r: campagne["runs"].index(r.name)
        )
    else:
        choisis = sorted((r for r in runs if r.name.startswith(campagne["prefixe"])), key=lambda r: r.name)
    resultat: dict[str, list] = {}
    for r in choisis:
        cle = re.sub(r"-s\d+$", "", r.name).removeprefix(campagne.get("prefixe", ""))
        resultat.setdefault(campagne.get("etiquettes", {}).get(cle, cle), []).append(r)
    return resultat


def runset(nom: str, runs: list) -> wr.Runset:
    # groupé par groupe W&B : toutes les graines d'une configuration en une courbe, moyenne ± écart-type
    return wr.Runset(
        entity=ENTITE,
        project=PROJET,
        name=nom,
        filters=f'Metric("ID") in {[r.id for r in runs]!r}',
        groupby=["group"],
    )


def grille(confs: dict[str, list]) -> wr.PanelGrid:
    # légende : le nom de la configuration (le runset), sans le « group: mathis » du regroupement
    moyenne = {"groupby_aggfunc": "mean", "groupby_rangefunc": "stddev", "legend_template": "${runsetName}"}
    return wr.PanelGrid(
        runsets=[runset(nom, runs) for nom, runs in confs.items()],
        panels=[
            wr.LinePlot(
                title="Réussite pendant l'entraînement (40 vols sans bruit)",
                x="Step",
                y=["eval/success_rate"],
                range_y=(0, 1),
                smoothing_factor=0.6,
                smoothing_type="exponential",
                title_x="décisions",
                **moyenne,
                layout=wr.Layout(x=0, y=0, w=14, h=8),
            ),
            wr.BarPlot(
                title="Réussite au contrat (100 vols)",
                metrics=["contract/success_rate"],
                range_x=(0, 1),
                **moyenne,
                layout=wr.Layout(x=14, y=0, w=10, h=8),
            ),
        ],
    )


def pourcent(runs: list) -> str:
    v = [100 * r.summary["contract/success_rate"] for r in runs]
    m = sum(v) / len(v)
    if len(v) == 1:
        return f"{m:.0f} % (1 graine)"
    e = (sum((x - m) ** 2 for x in v) / (len(v) - 1)) ** 0.5
    return f"{m:.0f} % ± {e:.0f} ({len(v)} graines)"


# ------------------------------------------------------------------------------------- le texte


def md(texte: str) -> wr.MarkdownBlock:
    return wr.MarkdownBlock(text=texte.strip())


INTRODUCTION = """
Nous apprenons à une fusée à se poser sur une barge en mer, par apprentissage par renforcement, dans un
simulateur 3D écrit avec MuJoCo et compatible Gymnasium. Le problème se durcit en cinq phases : barge fixe,
barge mobile, carburant limité, vagues, puis vent. Nous avons évalué PPO, SAC, TD3, TRPO et TQC. **L'agent
retenu, un PPO à réseau par groupes entraîné au calme, se pose en un seul allumage du moteur dans 95 à 96 %
des vols des phases 2 à 4, vagues et vent compris, et dans 100 % des vols des phases 0 et 1.**

Ce rapport rassemble les expériences et leurs graphiques. L'article (PDF) donne le détail des méthodes et des
analyses ; les deux disent la même chose.
"""

PROBLEME = """
La fusée est un cylindre de 10 m de haut, de 1 000 kg à vide. Son moteur pousse jusqu'à 19 620 N (deux fois
son poids à vide) et sa tuyère s'oriente de ±10° sur deux axes ; des propulseurs d'attitude (RCS) la font
tourner sans carburant. La barge a un pont de 15 × 15 m. La fusée part de 80 à 120 m au-dessus du pont,
jusqu'à 30 m à côté, en descendant de 5 à 15 m/s. Un vol dure au plus 30 s.

| Phase | Ce qui s'ajoute | Seuil | PD écrit à la main |
|---|---|---|---|
| 0 | Barge immobile ; commandes : poussée et tuyère | 95 % | 100 % |
| 1 | La barge dérive, jusqu'à 3 m/s | 90 % | 100 % |
| 2 | 50 kg de carburant ; poussée d'au moins 60 % une fois allumé ; RCS | 85 % | 100 % |
| 3 | Vagues : le pont monte de ±0,5 m et bascule de ±2,1° | 80 % | 97 % |
| 4 | Vent de 0 à 8 m/s, rafales de ±3 m/s | 75 % | 96 % |

Une phase n'entre dans le contrat que si un contrôleur proportionnel-dérivé (PD) la valide : il prouve qu'elle
est faisable et donne une référence à battre.
"""

PROTOCOLE = """
- **Contrat** : chaque agent est évalué sur 100 vols fixes (graines 10 000 à 10 099), jamais vus à
  l'entraînement, en jouant l'action moyenne de sa politique. C'est la mesure `contract/success_rate` des
  graphiques.
- **Vol réussi** : quatre pieds sur le pont, vitesse relative sous 0,2 m/s, rotation sous 0,1 rad/s. Au-delà
  de 2 m/s au contact, l'atterrissage est dur et compte comme un échec.
- **Autres mesures**, sur les vols réussis : précision (distance médiane au centre du pont), carburant
  restant, nombre d'allumages, vitesse au contact.
- **Pendant l'entraînement** (`eval/success_rate`) : tous les 25 000 pas, 40 vols sans bruit sur des départs
  réservés ; le meilleur modèle est gardé.
- **Graines** : deux entraînements identiques avec deux graines différentes donnent des agents différents.
  Chaque configuration est répétée sur 2 à 8 graines ; les graphiques montrent la moyenne et l'écart-type
  entre graines.
- **Choix du modèle final** : sur un lot distinct de 500 départs par phase (graines 30 000 à 30 499).
"""

MDP = """
**Observation** : 26 valeurs en phases 0 et 1, 27 en phase 2, 32 à partir de la phase 3, ramenées à l'ordre de
l'unité. Position et vitesse du bas des pieds par rapport au pont, dans le repère de cap de la fusée ; écart à
une vitesse de référence ; altitude en échelle logarithmique ; orientation et rotation ; vitesse de la barge ;
contact de chaque pied ; temps et carburant restants. L'agent ne voit ni le vent ni la houle à venir : le
problème est partiellement observable.

**Actions** : six valeurs continues dans [−1, 1] : poussée, tuyère (2 axes), RCS (3 axes) ; trois en phases 0
et 1. Le sujet conseille des actions discrètes, mais poussée et tuyère sont continues par nature, et cinq
valeurs par commande donneraient déjà 5⁶ = 15 625 actions.

**Dynamique** : MuJoCo, pas de 2 ms ; une décision toutes les 0,1 s (au plus 300 par vol). Le départ, la
dérive de la barge, les vagues et le vent sont tirés de la graine de l'épisode.

**Récompense** : un guidage par potentiel vers une vitesse de référence (il ne change pas la politique
optimale, Ng et al. 1999), un coût du carburant brûlé et une récompense de fin de vol :
"""

RECOMPENSE = r"""
r_t = \gamma\,\Phi(s_{t+1}) - \Phi(s_t) - c\,\Delta m_t + R_\text{fin}, \qquad
\Phi(s) = -\bigl(\lVert v - v_\text{ref}(p)\rVert + 0{,}2\,\lVert p\rVert + 10\,\theta +
5\,\lVert\omega\rVert\bigr) + 2{,}5\,n_\text{pieds}
"""

FINS = """
avec γ = 0,998 et c = 1 par kg. Les fins sont graduées : posée +100 à +150 ; atterrissage dur −50 à −100 ;
crash, mer, sortie de zone ou temps écoulé −100. Compter le temps écoulé comme un échec est essentiel : avec
la première récompense, attendre ne coûtait rien, et cinq agents successifs ont appris à planer.
"""

METHODES = """
**Algorithmes** (Stable-Baselines3) :

| | PPO | SAC | TD3 |
|---|---|---|---|
| Données | sur politique, jetées après usage | mémoire de transitions | mémoire de transitions |
| Politique | gaussienne | gaussienne, entropie maximale | déterministe |
| Exploration | bruit appris | bruit appris | bruit fixe |
| Atout | stabilité | réutilise les transitions | réutilise les transitions |
| Faiblesse | beaucoup de transitions | sensible à l'échelle de la récompense | instable |

Hugo a aussi essayé TRPO (contrainte KL sur la mise à jour) et TQC (distribution des retours, quantiles hauts
écartés). Ici l'atterrissage, qui porte l'essentiel de la récompense, arrive à la fin d'un vol de 300
décisions, et les transitions coûtent peu (3 500 par seconde) : la stabilité de PPO compte plus que l'économie
de transitions des méthodes hors politique.

**Exploration** : l'écart-type de la politique démarre à 0,6 et un bonus d'entropie de 0,005 l'empêche de
s'effondrer. Le bruit est délicat sur la poussée : près du seuil d'allumage, il fait clignoter le moteur, et
avec un seul allumage, allumer trop tôt est définitif. Un curriculum fait passer les départs d'une position
facile (2 à 6 m au-dessus du pont) à ceux du contrat dès que l'agent réussit 80 % de 20 vols sans bruit.

**Réseaux** : le perceptron par défaut de SB3 lit toute l'observation d'un bloc. Le relais de Quentin et
l'agent de Mathis utilisent un réseau par groupes, qui passe chaque groupe (guidage, attitude, contexte) dans
son propre encodeur de 64 neurones (LayerNorm, SiLU) avant une fusion et une tête de 256 neurones. En phase 0,
à budget égal, il atteint les départs complets en 316 000 décisions contre 881 000 pour le perceptron, et
divise par trois l'écart au centre (0,22 m contre 0,64 m).
"""

MATHIS = """
Mathis a gardé PPO avec un réseau par groupes, entraîné en phase 2 puis rejoué tel quel en phases 3 et 4, et a
contraint le moteur à un seul allumage. Chaque configuration est répétée sur 1 à 8 graines : courbes et barres
montrent la moyenne et l'écart-type entre graines. Les quinze campagnes sont détaillées dans l'annexe A de
l'article.
"""

COMPARAISON = """
Meilleur résultat de chaque approche sur les 100 vols du contrat (%). Les environnements diffèrent dans le
détail : un ou deux points d'écart ne départagent personne.

| Pilote | Phase 0 | 1 | 2 | 3 | 4 | Allumages |
|---|---|---|---|---|---|---|
| *Seuil du contrat* | *95* | *90* | *85* | *80* | *75* | |
| PD écrit à la main | 100 | 100 | 100 | 97 | 96 | 1 |
| PPO, commande directe (Hugo) | 98 | 87 | – | 21 | 20 | – |
| SAC, commande directe (Hugo) | 95 | – | – | – | – | – |
| Relais de deux PPO (Quentin) | 100 | 100 | 100 | 95 | 96 | 12 |
| **Modèle final (Mathis)** | **100** | **100** | **95** | **96** | **95** | **1** |

Le relais de Quentin et le modèle final valident les cinq phases, à un point près en phases 3 et 4. Le relais
allume le moteur 12 fois par vol et finit avec 12,5 kg de carburant en phase 4 ; le modèle final l'allume une
fois et en garde 17,6 kg. C'est la raison de notre choix.

**Analyse statistique.** 95 réussites sur 100 donnent un intervalle de Wilson à 95 % d'environ 89 à 98 %. Sur
les 100 départs appariés de phase 2, le PD réussit tous les vols et le modèle final en manque cinq : le test
exact de McNemar donne p = 0,0625, donc pas de différence démontrée. La variabilité entre graines
d'entraînement est l'autre source d'incertitude : à configuration égale, la réussite varie de 86 à 95 %.
"""

SOLUTION = """
Deux modèles PPO de même architecture : l'un, entraîné en phase 2 pendant 6 millions de décisions avec un seul
allumage et des bonus de pose (vol court, stabilisation rapide, contact doux), pilote les phases 2 à 4 ;
l'autre, entraîné en phase 0 pendant 1,5 million de décisions, pilote les phases 0 et 1.

| Réglage | Valeur | Réglage | Valeur |
|---|---|---|---|
| Environnements en parallèle | 8 | Facteur d'actualisation γ | 0,998 |
| Décisions par collecte et par env. | 1 024 | λ de GAE | 0,95 |
| Taille des mini-lots | 256 | Écrêtage | 0,2 |
| Passes par collecte | 10 | Poids de l'entropie | 0,005 |
| Taux d'apprentissage | 3·10⁻⁴ | Poids de la perte du critique | 0,5 |
| Norme maximale du gradient | 0,5 | Log écart-type initial | −0,5 |
| Encodeur d'un groupe | 64 | Retours mis à l'échelle | oui |
| Fusion et tête | 256 | Encodeurs partagés (acteur, critique) | non |

Ces réglages ont été fixés tôt puis modifiés un à un, sans balayage systématique.

| | Phase 2 | Phase 3 | Phase 4 |
|---|---|---|---|
| **Réussite, 100 vols du contrat** | **95 %** | **96 %** | **95 %** |
| PD à un seul allumage, mêmes vols | 100 % | 97 % | 96 % |
| Réussite, 500 vols de sélection | 98,8 % | 99,0 % | 98,4 % |
| Précision | 0,94 m | 1,05 m | 1,27 m |
| Vitesse verticale au contact | 1,30 m/s | 1,21 m/s | 1,39 m/s |
| Carburant restant | 17,5 kg | 17,6 kg | 17,6 kg |

En phase 2, il se pose en 8,2 s contre 9,9 s pour le PD et garde 17,5 kg de carburant contre 12,2 kg ; le PD
touche le pont plus doucement (1,0 m/s). **Les échecs** viennent surtout des départs à la fois très décalés et
bas : 8 % des vols, mais la moitié des échecs. Dans 18 échecs sur 23, le réservoir est vide : sans
aérodynamique, seul le moteur déplace la fusée sur le côté, et le carburant s'épuise avant la fin du freinage.
"""

LIMITES = """
- **Le simulateur** : pas d'aérodynamique (pas de vitesse limite, d'où des départs à 100 m), actionneurs
  instantanés (la poussée passe de 60 à 100 % d'un pas à l'autre), vent sans couple, état observé exact, sans
  bruit ni retard.
- **Les méthodes** : deux familles de réseaux seulement, hyperparamètres réglés un à un plutôt que par
  balayage, budgets inégaux entre algorithmes : notre comparaison justifie un choix, pas un classement
  général.
- **Les expériences** : 100 vols et 2 à 4 graines suffisent à voir les grands écarts, pas à départager des
  configurations proches. Toutes nos configurations à un seul allumage plafonnent vers 92 % en moyenne.
- **Perspectives** : tirer plus souvent les départs difficiles, ajouter la traînée et un freinage en altitude,
  une dynamique des actionneurs, une observation bruitée et une randomisation de la masse et de la poussée ;
  une grille croisant taux d'apprentissage et poids de l'entropie.
"""

CONCLUSION = """
Le modèle retenu valide les cinq phases du contrat en n'allumant son moteur qu'une fois : 100 % des vols en
phases 0 et 1, 95 à 96 % en phases 2 à 4. Le problème s'est révélé adapté à l'apprentissage par renforcement à
condition d'être bien posé : tant que la récompense laissait une stratégie plus rentable que l'atterrissage,
ou que l'horizon de l'agent était plus court qu'un vol, aucun agent ne se posait. Nous avons avancé en
mesurant avant de changer, et la variance entre graines nous a imposé des répétitions : une configuration
mesurée à 96 % sur une graine atteint 84 % ± 9 sur quatre.
"""


# ------------------------------------------------------------------------------------- assemblage


def parties_equipe() -> list:
    """Les parties de Hugo et de Quentin du rapport de Quentin, un niveau de titre plus bas."""
    blocs = wr.Report.from_url(SOURCE_EQUIPE).blocks
    debut = next(i for i, b in enumerate(blocs) if isinstance(b, wr.H1) and "Hugo" in str(b.text))
    fin = next(i for i, b in enumerate(blocs) if isinstance(b, wr.H1) and "Mathis" in str(b.text))
    plus_bas = {wr.H1: wr.H2, wr.H2: wr.H3}
    return [plus_bas[type(b)](text=b.text) if type(b) in plus_bas else b for b in blocs[debut:fin]]


def blocs_mathis(runs: list) -> list:
    campagnes = {
        c["nom"]: configurations(c, runs) for c in EXPERIENCES["campagne"] if c.get("groupe") == "mathis"
    }
    blocs = [wr.H2("Mathis — PPO par groupes et un seul allumage"), md(MATHIS)]
    for titre, choix, reponse in PARTIE_MATHIS:
        confs = {}
        for nom, noms in choix:
            for etiquette, r in campagnes[nom].items():
                if noms is None or etiquette in noms:
                    confs[etiquette if noms is None else noms[etiquette]] = r
        chiffres = " · ".join(f"{nom} : {pourcent(r)}" for nom, r in confs.items())
        blocs += [wr.H3(titre), md(reponse), grille(confs), md(chiffres)]
    return blocs


def rapport() -> wr.Report:
    runs = runs_du_projet()
    liens = []
    for i, (texte, url) in enumerate(LIENS):
        liens += ([" · "] if i else []) + [wr.Link(texte, url=url)]
    blocs = [
        wr.P("Hugo Rodrigues · Quentin Bouchot · Mathis Lambert — CPE Lyon, décembre 2026"),
        wr.P(liens),
        md(INTRODUCTION),
        wr.TableOfContents(),
        wr.H1("1. Le problème"),
        md(PROBLEME),
        wr.H2("Protocole et mesures"),
        md(PROTOCOLE),
        wr.H1("2. Le MDP"),
        md(MDP),
        wr.LatexBlock(text=RECOMPENSE.strip()),
        md(FINS),
        wr.H1("3. Méthodes"),
        md(METHODES),
        wr.H1("4. Expériences"),
        *parties_equipe(),
        *blocs_mathis(runs),
        wr.H1("5. Comparaison des approches"),
        md(COMPARAISON),
        wr.H1("6. Le modèle final"),
        md(SOLUTION),
        wr.H1("7. Limites et perspectives"),
        md(LIMITES),
        wr.H1("8. Conclusion"),
        md(CONCLUSION),
    ]
    return wr.Report(
        entity=ENTITE,
        project=PROJET,
        title="Atterrissage autonome d'une fusée par apprentissage par renforcement",
        description="Problème, MDP, méthodes, expériences des trois membres, modèle final et limites.",
        blocks=blocs,
        width="fixed",
    )


if __name__ == "__main__":
    nouveau = rapport()
    if "--nouveau" in sys.argv:
        nouveau.save(draft=True)
        print(nouveau.url)
    else:
        r = wr.Report.from_url(RAPPORT)
        r.title, r.description, r.blocks, r.width = (
            nouveau.title,
            nouveau.description,
            nouveau.blocks,
            nouveau.width,
        )
        r.save(draft=False)
        print(r.url)
