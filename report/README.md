# Rapport

Le rapport final du projet, sous forme d'article (LaTeX). Il complète le rapport W&B demandé par les consignes : les
graphiques interactifs restent sur W&B, l'article raconte et analyse.

## Compiler

```
make            # → build/rapport.pdf
```

Il faut [tectonic](https://tectonic-typesetting.github.io) (`brew install tectonic` : un seul exécutable, il
télécharge lui-même les paquets LaTeX au premier passage), ou à défaut une distribution TeX avec `latexmk` et
XeLaTeX. Sur Overleaf : importer le dossier `report/`, compilateur XeLaTeX.

## Organisation

| Chemin | Contenu |
|---|---|
| `main.tex` | le document : il assemble les sections, la bibliographie et les annexes |
| `preamble.tex`, `macros.tex` | mise en page et macros communes (`\modele`, `\campagne`, `\moy`, `\bande`, `\afaire`…) |
| `sections/` | une section par fichier ; `05a-hugo.tex`, `05b-quentin.tex`, `05c-mathis.tex` : la partie de chacun |
| `annexes/` | annexes ; l'annexe A est générée |
| `references.bib` | bibliographie (natbib, BibTeX) |
| `figures/` | images faites à la main : rendus de la démo, bandes d'images des vols |
| `generated/` | ce que produisent les scripts (versionné : le PDF se compile sans W&B) |
| `scripts/` | données W&B → annexe A et figures |

## Les données

```
make donnees    # télécharge les runs W&B, régénère l'annexe A et les figures
make annexe     # annexe A seule, depuis generated/runs.json
make figures    # figures seules, depuis generated/runs.json
```

- `scripts/telecharger.py` : tous les runs du projet W&B de l'équipe → `generated/runs.json` (nom, groupe, état,
  quelques réglages, mesures finales). Les autres scripts ne lisent que ce fichier.
- `scripts/experiences.toml` : **les campagnes retenues pour l'annexe A**. Chacune pose une question et y répond ;
  ses runs sont désignés par un préfixe de nom ou une liste. Ce qui n'apporte rien (essais de démarrage, doublons,
  versions abandonnées) va dans `[[ecartee]]`, avec son motif. Seuls les runs terminés avec un score au contrat
  sont comptés.
- `scripts/annexe.py` : l'annexe A (`generated/annexe-experiences.tex`), une ligne par configuration, résumée sur
  ses graines (moyenne ± écart-type).
- `scripts/figures.py` : les figures, en PDF vectoriel, dans le style du document. Une figure = une fonction
  décorée par `@figure("nom")`, incluse avec `\includegraphics{fig-nom}`.

## Écrire sa partie

- Sa section d'expériences (`sections/05?-prenom.tex`) suit le même plan pour les trois : approche et hypothèse,
  mise en place, protocole, résultats, analyse, limites.
- Ses campagnes : des blocs `[[campagne]]` dans `scripts/experiences.toml` avec son groupe W&B, puis
  `make annexe`.
- Les points à compléter sont marqués `\afaire{…}` (en orange dans le PDF) ; les commentaires `%` disent ce qui est
  attendu.
- Les GIF ne s'animent pas dans un PDF : une bande de 4 ou 5 images du vol avec `\bande{préfixe}{n}{légende}{url}`,
  et un QR code vers l'animation.
- Citer avec `\citet{cle}` ou `\citep{cle}` (clés dans `references.bib`, à vérifier avant le rendu).
