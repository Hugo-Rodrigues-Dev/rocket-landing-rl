# Rapport

L'article du projet, en LaTeX.

## Compiler

```
tectonic report/main.tex          # → report/main.pdf
```

[tectonic](https://tectonic-typesetting.github.io) est un compilateur LaTeX en un seul exécutable, qui télécharge
lui-même les paquets au premier passage : `brew install tectonic` (macOS), `scoop install tectonic` ou l'archive
Windows des [versions publiées](https://github.com/tectonic-typesetting/tectonic/releases) (Windows). Sans rien
installer : importer le dossier `report/` sur Overleaf, compilateur XeLaTeX.

## Les fichiers

| Fichier                     | Contenu                                                                                                             |
| --------------------------- | ------------------------------------------------------------------------------------------------------------------- |
| `main.tex`                | le document : sections, bibliographie, annexes                                                                      |
| `preamble.tex`            | mise en page et macros (`\modele`, `\campagne`, `\moy`, `\bande`, `\afaire`…)                            |
| `sections/`, `annexes/` | un fichier par section ; la partie de chacun : `sections/05a-hugo.tex`, `05b-quentin.tex`, `05c-mathis.tex`   |
| `references.bib`          | bibliographie                                                                                                       |
| `figures/`                | images faites à la main (rendus de la démo, bandes d'images des vols)                                             |
| `experiences.toml`        | les campagnes retenues pour l'annexe A : une question, une réponse ; ce qui n'apporte rien va dans `[[ecartee]]` |
| `donnees.py`              | W&B → `generated/` : l'annexe A et les figures (versionnés : compiler ne demande pas W&B)                       |
| `wandb_rapport.py` | le rapport W&B publié (annexe W&B), depuis `experiences.toml` : `WANDB_BASE_URL=https://api.forge.coreweave.com uv run report/wandb_rapport.py` |
| `scene.py` | les rendus MuJoCo de la scène (`figures/scene-*.png`) : `uv run python report/scene.py` |
| `vols.py` | la poussée de trois pilotes sur un même vol (`figures/vol-allumages.pdf`) : `uv run python report/vols.py` |
| `echecs.py` | `figures/echecs-departs.pdf` : départ des vols jamais vus du modèle final, selon l'issue (section 7) |

```
uv run report/donnees.py          # seulement après de nouvelles expériences
```

## Écrire sa partie

- Même plan pour les trois parties d'expériences : approche et hypothèse, mise en place, protocole, résultats,
  analyse, limites. Les commentaires `%` disent ce qui est attendu ; `\afaire{…}` s'affiche en orange.
- Ses campagnes : des blocs `[[campagne]]` dans `experiences.toml`, avec son groupe W&B, puis `donnees.py`.
- Un GIF ne s'anime pas dans un PDF : `\bande{préfixe}{n}{légende}{url}` met une bande de n images du vol et un QR
  code vers l'animation.
- Citer avec `\citet{cle}` ou `\citep{cle}` (clés dans `references.bib`).
