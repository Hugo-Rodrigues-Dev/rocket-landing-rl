# Mathis

Environnement et agents de Mathis. Voir le [contrat](../../CONTRACT.md) pour le problème et les critères.

## Où j'en suis

**Modèles finaux** (étape 16, un seul allumage dès la phase 2, comme un Falcon 9 ; choisis sur 500 vols jamais vus par phase, puis 100 vols du contrat) :

| Phase | Validée | Réussite au contrat | Sur 500 vols jamais vus | Précision | Contact | Stabilisation | Carburant restant | Modèle |
|---|---|---|---|---|---|---|---|---|
| 0 | ✅ (95 %) | **100 %** | 100 % | 0,29 m | −1,09 m/s | 0,10 s | — | [`ppo-final-phase0.zip`](models/ppo-final-phase0.zip) |
| 1 | ✅ (90 %) | **100 %** | 100 % | 0,69 m | −1,07 m/s | 0,26 s | — | le même, jamais entraîné sur la barge mobile |
| 2 | ✅ (85 %) | **95 %** | 98,8 % | 0,94 m | −1,30 m/s | 0,38 s | 17,5 kg | [`ppo-final-phase2.zip`](models/ppo-final-phase2.zip), 1 allumage |
| 3 | ✅ (80 %) | **96 %** | 99,0 % | 1,05 m | −1,21 m/s | 0,89 s | 17,6 kg | le même, sans avoir vu les vagues |
| 4 | ✅ (75 %) | **95 %** | 98,4 % | 1,27 m | −1,39 m/s | 0,92 s | 17,6 kg | le même, sans avoir vu ni vagues ni vent |

Se rejouent avec `--set single_burn=true` (phases 2 à 4) ; l'observation (v1) est choisie d'après le modèle.

**Modèles précédents**, toujours exécutables (le modèle de démo rallume en moyenne 14 fois par vol) :

| Phase | Validée | Taux de réussite | Précision (médiane) | Vitesse au contact | Algorithme |
|---|---|---|---|---|---|
| 0 | ✅ (seuil 95 %) | 100 % | 0,22 m | −0,77 m/s | PPO + notre réseau `grouped`, 1,5 M pas ([modèle](models/ppo-grouped-phase0.zip)) |
| 0 | ✅ | 100 % | 0,64 m | −0,39 m/s | PPO + MLP de SB3, 1,5 M pas ([modèle](models/ppo-phase0.zip)) |
| 1 | ✅ (seuil 90 %) | 99 % | 0,95 m | −0,64 m/s | PPO + `grouped`, jamais entraîné sur la barge mobile |
| 1 | ✅ | 99 % | 1,28 m | −0,46 m/s | PPO + MLP de SB3, idem |
| 2 | ✅ (seuil 85 %, contrat v2) | **100 %** (500/500 sur d'autres graines ; avant l'étape 13 : 98 % pour le meilleur modèle, 90 % ± 4 % sur 4 graines) | 0,68 m | −1,2 m/s | PPO + `grouped-separe` (critique séparé), 3 M pas ([modèle](models/ppo-separe-phase2.zip), modèle de démo, étape 13) |
| 3 | ✅ (seuil 80 %, bascule ± 2,1°) | **98 %** (98,6 % sur 500 autres vols ; avant l'étape 13 : 91 %) | 0,77 m | — | le même modèle, entraîné en phase 2 seulement, sans voir le pont |
| 4 | ✅ (seuil 75 %, vent) | **98 %** | — | −1,2 m/s | le même modèle, sans avoir jamais vu de vent (étape 15) |

Référence à battre, le contrôleur PD écrit à la main (graines d'évaluation 10 000 à 10 099) :

| Phase | Taux de réussite | Précision (médiane) | Vitesse au contact | Inclinaison au contact | Carburant restant |
|---|---|---|---|---|---|
| 0 | 100 % | 0,28 m | −0,64 m/s | 1,8° | — |
| 1 | 100 % | 1,02 m | −0,60 m/s | 2,3° | — |
| 2 (RCS, 80 kg) | 100 % | 1,52 m | −0,76 m/s | 2,0° | 32,8 kg |
| 2, un seul allumage | 95 % | 1,67 m | −1,05 m/s | 2,6° | 41,4 kg |
| 2 (50 kg), un seul allumage, vitesse latérale annulée près du pont | 96 % | 2,29 m | −1,01 m/s | 1,9° | 14,4 kg |
| 3 (vagues ± 3°, 50 kg), idem, aligné sur le pont | 90 % | 2,34 m | −1,01 m/s | 2,1° | 14,3 kg |
| 3 (vagues ± 2,1°, jambes amorties), idem | 96 % | — | — | — | — |
| **2, un seul allumage, allumage latéral corrigé (étape 12)** | **100 %** | 2,65 m | — | — | 12,2 kg |
| **3, idem** | **100 %** | 2,19 m | — | — | 11,8 kg |

## Avancement de l'environnement

| Étape | Contenu | État |
|---|---|---|
| 1 | Scène MuJoCo : mer, barge, fusée | ✅ |
| 2 | Moteur : poussée et tuyère | ✅ |
| 3 | Enveloppe Gymnasium : espaces, `reset`, `step`, fins d'épisode | ✅ |
| 4 | Récompense, vérifiée avec un contrôleur PD de référence | ✅ |
| 5 | Premiers apprentissages : cinq versions, cinq échecs instructifs | ✅ |
| 6 | Refonte de la récompense et de l'observation, sans versions héritées | ✅ phases 0 et 1 validées par PPO |
| 7 | Phase 2 : carburant, poussée minimale, RCS, curriculum jugé sans bruit | ✅ PPO à 96 % (contrat v2 : 50 kg, RCS) |
| 8 | Moteur, RCS et barge en actionneurs MuJoCo : simulation ×3,5 à ×4,7 | ✅ entraînement PPO ×1,4 |
| 9 | Évaluations jouées en lot, lecture des contacts accélérée | ✅ entraînement PPO ×2,3 (×3 depuis l'étape 7) |
| 10 | Phase 3 : vagues (pont qui monte, descend et bascule), observation du pont | ✅ PD à 90 % ; PPO : voir l'étape 11 |
| 11 | Bascule du pont ± 2,1° (contrat, [PR #8](https://github.com/Hugo-Rodrigues-Dev/rocket-landing-rl/pull/8)), jambes amorties | ✅ phase 3 validée par PPO (91 %) |
| 12 | PD à un seul allumage : l'excédent de poussée minimale compte pour le rattrapage latéral | ✅ PD à 100 % en phases 2 et 3 |
| 13 | Ce qui fait apprendre PPO : critique séparé, réseau large, retours normalisés | ✅ PPO à 97-100 % en phase 2 depuis zéro, 95-99 % en phase 3 sans réentraînement |
| 14 | Un seul allumage (moteur qui ne coupe plus) et bonus d'efficacité : vol court, stabilisation rapide | ✅ PPO à 91 % ± 2 % en phase 2, un allumage, plus rapide et plus économe que le PD |
| 15 | Phase 4 : vent et rafales ; toucher doux, guidage d'un suicide burn | ✅ phase 4 validée sans réentraînement : 98 % (rallume), 95 % avec un seul allumage |
| 16 | Observation v2 et exploration testées (non retenues) ; finale de 6 M de pas, modèles finaux choisis par des règles fixées à l'avance | ✅ un seul allumage : 95 à 96 % au contrat en phases 2 à 4, ~99 % sur 500 vols jamais vus |

## Journal visuel

Captures rangées dans [`docs/captures/<etape>/`](docs/captures/), régénérées avec `uv run python -m rocket_mathis.viz.capture etape-N`.

### Étape 1 : la scène (20/11/2026)

| Fusée posée | Vue d'ensemble | Descente |
|---|---|---|
| ![Fusée posée](docs/captures/etape-1/fusee-posee.png) | ![Vue d'ensemble](docs/captures/etape-1/vue-ensemble.png) | ![Descente](docs/captures/etape-1/descente.png) |

### Étape 2 : le moteur (20/11/2026)

| Vol stationnaire | Tuyère à 10° | Bascule après 1,5 s |
|---|---|---|
| ![Vol stationnaire](docs/captures/etape-2/vol-stationnaire.png) | ![Tuyère orientée](docs/captures/etape-2/tuyere-orientee.png) | ![Bascule](docs/captures/etape-2/basculement.png) |

### Étape 3 : l'environnement (20/11/2026)

| 8 départs du contrat, poussée = poids, sans pilotage : tous échouent | Moteur coupé : crash |
|---|---|
| ![Départs aléatoires](docs/captures/etape-3/departs-aleatoires.png) | ![Chute libre](docs/captures/etape-3/chute-libre-crash.png) |

### Étape 4 : récompense et contrôleur PD (20/11/2026)

| Mêmes 8 départs, avec le PD : tous posés | Approche (40 m) | Arrondi (8 m) | Posée |
|---|---|---|---|
| ![Trajectoires PD](docs/captures/etape-4/pd-trajectoires.png) | ![Approche](docs/captures/etape-4/pd-approche.png) | ![Arrondi](docs/captures/etape-4/pd-arrondi.png) | ![Posée](docs/captures/etape-4/pd-posee.png) |

### Correctif phase 1 : barge mobile (20/11/2026)

| Le PD suit la barge qui dérive (trace bleue) | Posée sur la barge en mouvement |
|---|---|
| ![Barge mobile](docs/captures/phase-1/pd-barge-mobile.png) | ![Posée](docs/captures/phase-1/pd-posee-barge-mobile.png) |

### Étape 5 : ce que les agents apprennent quand l'environnement est mal conçu (20/11/2026)

Ces versions ont été retirées du code à l'étape 6. On les reproduit avec `git checkout 189cc9e`, puis `--variant v1` à `v5`. Les mesures portent sur 20 épisodes au niveau facile, celui de l'entraînement.

| Version | Défaut | Ce que l'agent a appris | Issues |
|---|---|---|---|
| v1 | départ « facile » à 15–25 m, pas de coupure du moteur | planer vers 15 m sans toucher le pont | PPO : 75 % temps écoulé, 25 % hors zone. SAC : 85 / 15 % |
| v2 | Φ = 0 forcé en fin d'épisode | partir loin à basse altitude : sortir de la zone « encaisse » +\|Φ\| | 65 % hors zone, 35 % temps écoulé |
| v3 | pas de coupure du moteur : posée, la fusée glisse à l'eau | fuir le pont, puis basculer | 95 % hors zone |
| v4 | rester en l'air ne coûte rien, curriculum par paliers | PPO : 74 % posées au niveau 0, puis effondrement à 0 % au palier 0,1. SAC : se pose parfois, plane souvent | PPO : 0 %. SAC : 20–25 % posées |
| v5 | correctifs : coût de 0,1 par décision, curriculum mélangé, entropie PPO 0,005 | descendre au lieu de planer ; PPO passe le palier 0,1 sans oublier | essais courts (29/11) : PPO 60–68 % au niveau 0–0,1 (1,5 M pas). SAC 40 %, TD3 22 % (150 k pas, niveau 0) |

| v1 : PPO plane | v1 : SAC plane | v2 : PPO part au loin |
|---|---|---|
| ![v1 PPO](docs/captures/etape-5/v1-ppo.gif) | ![v1 SAC](docs/captures/etape-5/v1-sac.gif) | ![v2 PPO](docs/captures/etape-5/v2-ppo.gif) |

| v3 : PPO fuit et bascule | v4 : PPO après l'effondrement | v4 : SAC se pose, puis plane |
|---|---|---|
| ![v3 PPO](docs/captures/etape-5/v3-ppo.gif) | ![v4 PPO](docs/captures/etape-5/v4-ppo-effondrement.gif) | ![v4 SAC](docs/captures/etape-5/v4-sac.gif) |

| v5 : PPO, difficulté 0,1 (3 posées sur 4) | Référence : le PD depuis un départ du contrat |
|---|---|
| ![v5 PPO](docs/captures/etape-5/v5-ppo.gif) | ![PD](docs/captures/etape-5/pd-reference.gif) |

À retenir :
- Tant qu'un essai raté coûte −100 et qu'attendre ne coûte rien, l'agent apprend à ne rien tenter : planer ou fuir.
- Un guidage mal borné en fin d'épisode (v2) devient une source de points à exploiter.
- L'agent doit pouvoir **découvrir** le succès par hasard au début, sinon il n'apprend jamais à se poser (v1, v3).
- Un curriculum par paliers peut faire **oublier** ce qui était acquis (v4, PPO). Mélanger les difficultés l'évite (v5).
- Aucun agent n'a encore vu le départ du contrat : 0 % à l'évaluation, normal à ce stade.

## Le code

Dépendances à sens unique : `sim` → `env` → `control`, `rl` → `evaluation` → `experiments`, `viz`.

| Paquet | Contenu |
|---|---|
| [`sim/`](src/rocket_mathis/sim) | la physique MuJoCo, sans Gymnasium : scène (`scene.xml`), moteur et RCS, fusée (masse, carburant), barge (dérive, vagues, flottaison), capteurs (vitesse relative au pont, contacts) |
| [`env/`](src/rocket_mathis/env) | la tâche du contrat : `EnvConfig` (phases, tâche, choix de l'agent), départ, observation (une disposition par version : `observation/v1.py`, `v2.py`), récompense, fins d'épisode, et `RocketLandingEnv` qui assemble le tout |
| [`control/`](src/rocket_mathis/control) | les PD écrits à la main (impulsions, un seul allumage) : référence du contrat et guide du jump start |
| [`rl/`](src/rocket_mathis/rl) | réseaux (`mlp`, `grouped`) et transfert entre phases, création des modèles, callbacks (curriculum, meilleur modèle), jump start, entraînement |
| [`evaluation/`](src/rocket_mathis/evaluation) | registre de politiques (`pd`, `burn`, `random`, modèle `.zip`), vols joués en lot, mesures du contrat |
| [`experiments/`](src/rocket_mathis/experiments) | suites de campagnes, lancement parallèle, serveur MLflow et anti-veille, résumés, non-régression |
| [`viz/`](src/rocket_mathis/viz) | GIF, visualisation en direct, captures du journal |
| [`scripts/windows/`](scripts/windows) | lancer et suivre les campagnes sur le PC d'entraînement |

**Réglages.** `EnvConfig` regroupe la tâche du contrat (`start`, `barge`, `fuel`, `waves`, `end`, couples des RCS) et les choix de l'agent (`guidance`, `reward`, fréquence, repère, phase des RCS) ; `contract()` garde les seconds et remet la première. En ligne de commande, `--set fuel.mass=80` ou `--set w_fuel=2` (un nom unique suffit). Les PD ont leurs réglages en dataclasses (`PDGains`, `BurnSettings`, `AttitudeSettings`), l'entraînement aussi (`TrainConfig`, lancé par `Training(config).run()`), et les algorithmes sont dans un registre (`ALGORITHMS`).

Pour ajouter : un contrôleur → `control/` et une entrée dans `POLICIES` ; une version de l'observation → un module dans `env/observation/` qui définit sa `Layout`, et une entrée dans `LAYOUTS` (les modèles enregistrés gardent la leur, lue à leur taille) ; un algorithme → une entrée dans `ALGORITHMS` ; une suite → une entrée dans `experiments/suites.py` ; une phase → un groupe ou un réglage `has_…` dans `EnvConfig` et, si besoin, un module dans `sim/` (par exemple `WindConfig` et `sim/wind.py` pour la phase 4).

**Non-régression.** Un remaniement du code ne doit rien changer aux vols : `experiments/regression.py` rejoue 320 vols de référence (PD et PPO, phases 0 à 3) et les compare au bit près.

```bash
uv run python -m rocket_mathis.experiments.regression record ref.json   # avant
uv run python -m rocket_mathis.experiments.regression check ref.json    # après : « identique »
```

## Lancer

```bash
uv run python -m mujoco.viewer --mjcf players/mathis/src/rocket_mathis/sim/assets/scene.xml   # menu Key : petite_chute, descente
uv run pytest players/mathis
# environnement : gymnasium.make("rocket_mathis/RocketLanding-v0", config=EnvConfig(phase=0))
uv run python -m rocket_mathis.rl.train --algo ppo --steps 3000000 --n-envs 8   # entraînement : ppo, sac ou td3
uv run python -m rocket_mathis.rl.train --algo sac --steps 500000 --device cuda    # GPU : utile pour SAC et TD3 seulement
uv run python -m rocket_mathis.evaluation.evaluate players/mathis/models/ppo-phase0.zip --phase 1   # contrat : modèle .zip, pd ou random
uv run python -m rocket_mathis.rl.train --algo ppo --set gamma=0.995 w_vel=0   # ablation : n'importe quel champ de EnvConfig
uv run python -m rocket_mathis.rl.train --algo ppo --arch grouped   # notre réseau (networks.py) ; mlp = celui de SB3
uv run python -m rocket_mathis.rl.networks --full   # couches et nombre de paramètres de chaque réseau
MLFLOW_DISABLE_TELEMETRY=true uv run mlflow ui --backend-store-uri sqlite:///runs/mlflow.db   # suivi local des runs
uv run python -m rocket_mathis.viz.video <modèle.zip> --difficulty 0 --out <fichier.gif>   # GIF
uv run mjpython -m rocket_mathis.viz.watch players/mathis/models/ppo-grouped-phase2.zip --phase 2   # en direct (macOS : mjpython)
uv run python -m rocket_mathis.evaluation.evaluate burn --phase 2   # pd, burn (PD à un seul allumage), random ou modèle .zip
```

## Phase 2 : carburant et poussée minimale

80 kg de carburant, consommation `ṁ = T / (300 s · g)`, poussée de 60 % au moins quand le moteur tourne : 60 % de la poussée maximale dépasse le poids, le vol stationnaire est impossible. Dans [`env.py`](src/rocket_mathis/env/landing_env.py) :

- masse et inertie recalculées à chaque décision (simplification : le carburant est réparti comme la masse à vide) ;
- action de poussée : négative = moteur éteint, de 0 à 1 = de 60 à 100 % (au départ, l'agent allume le moteur une fois sur deux) ;
- une 27ᵉ observation, le carburant restant ; les phases 0 et 1 gardent leurs 26 valeurs et leurs modèles.

Le PD module le moteur par impulsions à 60 % quand il voudrait moins (sigma-delta).

**Profil de freinage.** Avec le profil linéaire des phases 0 et 1, la référence ne demande presque plus de freinage près du pont (0,25 m/s² à 1 m/s), alors que le moteur allumé freine d'au moins 1,1 m/s² : il faut couper et rallumer sans cesse. En phase 2, la référence suit donc une décélération constante, `v = √(v_min² + 2·a·h)` avec a = 2,5 m/s², tenable moteur allumé. Ce PD rallume pourtant 9 fois par vol (voir plus bas). Le PD anticipe la décélération demandée (sans quoi il suit le freinage avec ~1,7 m/s de retard). Résultats du PD en phase 2 :

| Profil de référence | Posées | Atterrissages durs | Carburant restant |
|---|---|---|---|
| Linéaire, PD sans anticipation | 96 % | 4 % | 9 kg |
| Freinage a = 2,5 m/s², PD sans anticipation | 55 % | 45 % | 35 kg |
| Freinage a = 2,5 m/s², PD avec anticipation | **100 %** | 0 % | **30,5 kg** |
| Linéaire, PD avec anticipation | 58 % | 42 % | 3 kg |

PPO (`grouped`) avec le profil linéaire plafonne au niveau 0,4 du curriculum (45 % d'atterrissages durs) ; arrêté à 1,36 M pas : **51 %** au contrat de phase 2 (20 durs, 25 à l'eau). Avec le profil de freinage : bloqué au niveau 0,2 jusqu'à 3 M pas, **49 %** au contrat (27 durs).

**Un seul allumage** ([`SingleBurnController`](src/rocket_mathis/control/single_burn.py), `evaluate burn --phase 2`). Le PD ci-dessus pulse : il suit un champ de vitesses et rallume dès qu'il voudrait moins de 60 %. Un vrai booster, lui, tombe librement puis allume une fois. Ce second PD fait pareil :

- allumage au plus tard, quand freiner jusqu'au pont demande 80 % de la poussée maximale, ou plus tôt si l'écart horizontal demande un brûlage plus long ;
- puis la décélération constante qui amène au pont, recalculée à chaque décision.

| PD (100 épisodes du contrat) | Carburant | Posées | Allumages | Carburant restant |
|---|---|---|---|---|
| Impulsions | 80 kg | **100 %** | 9,3 | 30,5 kg |
| Un seul allumage | 80 kg | 90 % | **1,0** | **41,9 kg** |
| Impulsions | 50 kg | 74 % | 8,7 | 6,2 kg |
| Un seul allumage | 50 kg | 84 % | **1,0** | 14,6 kg |

Ce que ça montre :

- Un seul allumage suffit, et il consomme moins.
- La limite est l'horizontal : seul le moteur déplace la fusée sur le côté, donc corriger 30 m d'écart demande un brûlage long (~38 kg).
- Les échecs (10 à 15 %) sont des fusées qui touchent avec de la vitesse latérale et basculent. Ils ne dépendent plus du carburant au-delà de ~55 kg.
- Sans RCS, la fusée allume avec l'inclinaison prise en chute libre et perd du temps à se réorienter : c'est l'argument pour avancer les RCS en phase 2 (proposition de contrat v2).

**RCS** (proposition de contrat v2, `rcs_phase = 2` ; `--set rcs_phase=4` pour le contrat actuel). Trois actions de plus, des couples purs dans le repère de la fusée (± 1 000 N·m en tangage et en lacet, ± 100 N·m en roulis), sans carburant, coupés au contact comme le moteur. Les deux PD s'en servent d'abord, et la tuyère complète. Avec les RCS, la fusée s'oriente pendant la chute libre et allume déjà dans le bon axe :

| PD (100 épisodes, avec RCS) | 80 kg | 60 kg | 50 kg | 40 kg |
|---|---|---|---|---|
| Impulsions | 100 % | 97 % | 80 % | 27 % |
| Un seul allumage | **95 %** (90 % sans RCS) | 88 % | **87 %** | 85 % |

- Avec 50 kg, le carburant départage les stratégies : le PD économe valide la phase (≥ 85 %), le PD qui rallume sans cesse échoue (80 %).
- Les modèles de phase 2 entraînés avant les RCS commandent 3 actions au lieu de 6 : ils se rejouent avec `--set rcs_phase=4`.

**Curriculum jugé sans bruit** ([`train.py`](src/rocket_mathis/rl/train.py)). Pourquoi PPO restait bloqué au niveau 0,2 : à ce niveau, la politique déterministe (l'action moyenne) se posait 9 fois sur 10, mais seulement 6 à 7 fois sur 10 avec le bruit d'exploration. Ce bruit fait clignoter le moteur allumé / éteint autour du seuil de l'action. Or le curriculum jugeait les épisodes d'entraînement, bruités. Il juge maintenant 20 vols déterministes au niveau atteint, tous les 20 000 pas, comme le fait l'évaluation du contrat.

**PPO en phase 2** (`grouped`, RCS, entraîné avec `--set fuel.mass=50`, 3 M pas, 65 min) :

| Avant (bruit, sans RCS) | Après (sans bruit, RCS) |
|---|---|
| bloqué au niveau 0,2 | départs du contrat atteints en **400 000 pas** |
| 49 % au contrat (80 kg) | **82 %** à 80 kg · **55 %** à 50 kg |

| PPO (96 %, 3 vols réussis) | PD un seul allumage |
|---|---|
| ![PPO phase 2](docs/captures/phase-2/ppo-phase2.gif) | ![PD un seul allumage](docs/captures/phase-2/pd-un-allumage.gif) |

Ce qui reste :

- **PPO a appris à pulser** : environ 9 allumages par vol, comme le PD à impulsions. Rien dans la récompense ne pousse à n'allumer qu'une fois. Le carburant ne coûte qu'à travers l'échec quand le réservoir se vide, un signal trop tardif pour être appris. D'où les 55 % à 50 kg, où il faut économiser.
- **Une erreur au lancement.** Les évaluations périodiques, qui choisissent le meilleur modèle, passent par `config.contract()`. Cette fonction remet les champs de la tâche à leurs valeurs par défaut, donc 80 kg. C'est voulu pour les ablations de récompense, jugées sur la vraie tâche. Mais ici le modèle s'entraînait à 50 kg et a été choisi à 80 kg. Pour viser le contrat v2, il faut que 50 kg soit la valeur par défaut, pas un `--set`.
- La courbe du contrat oscille entre 35 et 95 % d'une évaluation à l'autre, sur 20 vols : la politique reste instable après le dernier niveau.

**Coût du carburant** (`w_fuel`, par kg brûlé, 1 par défaut) et **50 kg par défaut** (contrat v2 ; `--set fuel.mass=80` pour le contrat actuel), pour que le meilleur modèle soit aussi choisi à 50 kg. Comparaison de quatre poids, en parallèle sur le PC, l'ordinateur gardé éveillé le temps de la campagne :

```bash
uv run python -m rocket_mathis.experiments.campaign phase2 --jobs 4 --n-envs 8   # ≈ 45 min sur le PC (4 runs en parallèle)
```

Résultats (30/11/2026), 100 vols du contrat à 50 kg, une graine par poids :

| Coût du carburant (par kg) | Réussite | Précision | Vitesse au contact | Allumages | Carburant restant | Pas pour atteindre le contrat |
|---|---|---|---|---|---|---|
| 0 | 81 % | 1,87 m | −1,24 m/s | 8,9 | 10,0 kg | 540 000 |
| 0,5 | 86 % | 1,99 m | −1,03 m/s | 9,6 | 8,8 kg | 700 000 |
| **1** | **96 %** | 1,93 m | **−0,90 m/s** | 14,2 | 3,8 kg | 680 000 |
| 2 | 82 % | 2,43 m | −1,50 m/s | 6,7 | 12,4 kg | 760 000 |

- **Phase 2 validée** (≥ 85 %) avec un coût de 1 par kg, contre 55 % sans coût ni sélection à 50 kg. Échecs : 2 atterrissages durs, 1 crash, 1 hors zone. Le meilleur modèle est choisi sur des graines d'entraînement, jamais sur celles du contrat.
- **Toujours pas un seul allumage** : 14 allumages par vol, et 3,8 kg restants. L'agent dose le carburant au plus juste au lieu d'apprendre le freinage en une fois ; un coût plus fort (2) réduit les allumages mais fait rater plus de vols.
- Une seule graine par poids : l'écart entre 96 % et 86 % est à confirmer sur plusieurs graines.

**Confirmation sur 4 graines** (`campaign phase2-graines`, 1/kg, simulation de l'étape 8, 28 min par run sur le PC) :

| Graine | 0 | 1 | 2 | 3 | Moyenne |
|---|---|---|---|---|---|
| Réussite | 93 % | 83 % | 88 % | 73 % | **84 % ± 9 %** |
| Allumages | 9,8 | 7,3 | 13,0 | 9,6 | 9,9 |
| Carburant restant | 7,4 kg | 11,7 kg | 4,4 kg | 8,5 kg | 8,0 kg |

- Les 96 % venaient d'une bonne graine : la moyenne est juste sous le seuil de 85 %, et 2 graines sur 4 le passent. La phase 2 est validée par notre meilleur modèle, pas encore de façon robuste.
- Les échecs varient d'une graine à l'autre : atterrissages durs (graine 1 : 17), basculements et chutes à l'eau (graine 3).

## Phase 3 : les vagues

Contrat : le pont monte et descend de ± 0,5 m (période 8 s) et bascule de ± 3° en roulis et en tangage (périodes de 6 à 10 s), phases au hasard. S'y ajoutent la barge mobile (phase 1), le carburant et les RCS (phase 2).

**Simulation** ([`scene.xml`](src/rocket_mathis/sim/assets/scene.xml), [`env.py`](src/rocket_mathis/env/landing_env.py)) :

- La barge a trois articulations de plus : montée, roulis et tangage autour du centre du pont. Ses cinq actionneurs reçoivent une commande par décision, calculée avec la matrice de masse de la barge entière. Calculées axe par axe, les forces ne faisaient suivre la vague au tangage qu'à 4 % près, car le centre de masse est 1 m sous le pivot. Le pont suit maintenant la vague à 1,3 mm et 0,002° près.
- Le poids de la barge est compensé et la poussée d'Archimède la rappelle vers sa flottaison : raideurs hydrostatiques ρ·g·S en hauteur et ρ·g·L·B³/12 en roulis et en tangage, amorties. La fusée posée l'enfonce de 4 mm. On ne réimpose jamais la position du pont : un saut de quelques mm sous une fusée posée la ferait rebondir.
- La vitesse relative se mesure par rapport au **point du pont sous la fusée** (projeté sur le pont, ramené à ses bords). Un premier essai prolongeait la rotation du pont jusqu'à la fusée : à 100 m de haut, une bascule de 0,055 rad/s faisait croire à un mouvement de 5 m/s, et les PD tombaient à 61 % et 28 %.
- Observation : 32 valeurs, soit 5 de plus que la phase 2. Ce sont l'inclinaison du pont (sa normale), sa vitesse verticale et sa vitesse angulaire, ce qu'un capteur sur la barge mesure, jamais le mouvement à venir. Dans `grouped`, elles rejoignent le groupe « contexte ».
- Les phases 0 à 2 sont inchangées : mêmes scores des PD et de PPO, à 0,002 m près sur la précision. Six tests dans [`test_waves.py`](tests/test_waves.py) vérifient l'amplitude, les périodes, le suivi sans saut, une fusée posée qui reste posée et la vitesse relative d'un point du pont.

**PD** (100 graines du contrat, 50 kg, RCS) :

| PD | Phase 2 | Phase 3 | + aligné sur le pont | + vitesse latérale annulée près du pont |
|---|---|---|---|---|
| À impulsions | 81 % | 72 % | 73 % | — |
| Un seul allumage | 87 % | 68 % | 78 % | **96 %** (phase 2) · **90 %** (phase 3) |

Comment on en est arrivé là :

1. **Diagnostic** : presque tous les échecs du PD à un seul allumage sont des fusées qui touchent puis basculent (inclinaison > 60°, compté « hors zone »). Au contact, elles arrivent plus inclinées par rapport au pont que celles qui se posent (4,6° contre 2,8°), avec deux fois plus de vitesse latérale (1,0 contre 0,6 m/s) et de rotation (0,27 contre 0,14 rad/s).
2. **S'aligner sur le pont** (`deck_align_height`) : sous 5 m, le PD vise la normale du pont et non plus la verticale, car le pont penche jusqu'à 4,2°. L'inclinaison relative au contact tombe à 1,8°.
3. **Annuler la vitesse latérale près du pont** (`settle_height`) : le PD visait encore une vitesse vers le centre du pont au moment de toucher, 0,6 m/s par mètre d'écart. Sous 35 m, cette consigne décroît jusqu'à 0. Mieux vaut toucher à 2 m du centre sans glisser que viser le centre en glissant. Ça profite aussi à la phase 2 (87 → 96 %).
4. **Réglages choisis sur d'autres graines** (20 000 à 20 199, 200 vols), jamais sur celles du contrat, qui ne servent qu'au score final. Optimum net à 30-35 m : en dessous la fusée glisse encore au contact, au-dessus elle n'atteint plus le pont (de 85 à 98 % en phase 2, 68 à 89 % en phase 3, entre 0 et 60 m). L'alignement donne un plateau entre 3 et 8 m. Durcir l'attitude ou adoucir l'approche plus tôt (`fade_height`) fait pire.

Le PD à impulsions reste à 73 % : ses échecs sont des atterrissages durs (24), un autre problème (il rallume près du pont) que ces deux corrections ne touchent pas. Le PD de référence de la phase 3 est donc celui à un seul allumage : **phase 3 validée par un PD simple (90 % ≥ 80 %)**, comme le demande le contrat v2.

Les balayages tournent sur le PC : 12 réglages × 200 vols en 24 s.

**PPO de bout en bout en phase 3** (`grouped`, réglages de la phase 2, 3 M de pas, 4 graines, ~40 min par run sur le PC) :

| Campagne | Niveau du curriculum atteint | Réussite au contrat | Échecs principaux |
|---|---|---|---|
| `phase3` : vagues du contrat dès le départ facile | 0,2 à 0,5 | **17 % ± 10 %** (2, 20, 22, 25 %) | atterrissages durs (3,5 m/s), chutes à l'eau |
| `phase3-vagues` : amplitude des vagues qui grandit avec le curriculum | 0,2 à 0,7 | **17 % ± 9 %** (22, 21, 4, 21 %) | idem |

- En phase 2, les mêmes réglages atteignaient les départs du contrat vers 775 000 pas. Ici, aucune graine ne dépasse le niveau 0,7 en 3 M de pas.
- Le curriculum sur les vagues fait monter un peu plus haut, sans changer le score : même avec 20 % de l'amplitude, PPO stagne. Les vagues ne sont donc pas le seul frein.
- Le modèle de phase 2, sans réentraînement et sans voir le pont (ses 27 observations seulement), fait 94 % en phase 3 sans vagues, 96 % à 20 % d'amplitude et **71 %** avec les vagues du contrat. La simulation n'est pas en cause : c'est l'apprentissage depuis zéro qui échoue.

**Transfert depuis le modèle de phase 2** (`--init` : mêmes poids, les 5 entrées du pont à 0, donc mêmes actions au départ ; vérifié par un test) :

| Campagne (4 graines, 3 M de pas) | Réussite au contrat |
|---|---|
| Modèle de phase 2, sans réentraînement | **71 %** |
| `phase3-transfert` : curriculum reparti du niveau 0 | 42 % ± 14 % (60, 40, 40, 27 %) |
| `phase3-transfert-n1` : curriculum au niveau 1 dès le départ (`--curriculum-start 1`) | 38 % ± 9 % (37, 51, 32, 31 %) |
| `phase3-transfert-critique` : idem, critique échauffé 300 000 pas la politique figée (`--critic-warmup`), puis `--lr 1e-4` | 71 % ± 0 % : le meilleur modèle est, pour les 4 graines, celui de l'échauffement (la politique de phase 2 inchangée) |

- Réentraîner fait **perdre** ce que le modèle savait : de 71 % à ~40 %, que le curriculum reparte du niveau 0 ou non. L'oubli ne vient donc pas des départs faciles, mais du réentraînement PPO lui-même.
- Suspect principal : le critique (la valeur estimée de chaque situation) n'a jamais vu de vagues. Ses premières estimations sont fausses, et les avantages calculés avec elles poussent la politique dans le mauvais sens avant qu'il ne se corrige.
- Échauffer le critique limite l'oubli (évaluations jusqu'à 60-70 % au lieu de ~40 %), mais aucune politique réentraînée ne fait mieux, en retour moyen sur 20 vols, que la politique de départ : le meilleur modèle retenu est partout celui d'avant le réentraînement, à 71 %. **En phase 3, PPO n'a donc encore rien appris au-delà du modèle de phase 2.**

**Jump start** ([`jumpstart.py`](src/rocket_mathis/rl/jumpstart.py), `--jump-start`, d'après [Uchendu et al. 2023](https://proceedings.mlr.press/v202/uchendu23a.html) et [Jiang et al. 2024](https://arxiv.org/html/2407.15083v1), ce dernier sur l'atterrissage de fusée). Le PD pilote le début de chaque épisode d'entraînement, jusqu'à une altitude de passation tirée entre un plancher et 130 m ; le plancher monte avec le curriculum (3 m au niveau 0, plus de PD au niveau 1). Les départs et les vagues sont ceux du contrat dès le début, et PPO apprend dans des états qu'un vrai vol traverse, au lieu des départs artificiels à quelques mètres du pont. Les décisions du PD ne sont pas dans les données de PPO, et l'évaluation se fait sans lui.

| Campagne `phase3-jumpstart` (PPO depuis zéro, 4 graines, 3 M de pas) | Réussite au contrat |
|---|---|
| Graines 0, 1, 2, 3 | 44, 58, 42, 60 % |
| Moyenne | **51 % ± 9 %** (contre 17 % avec le curriculum de départ) |

- Trois fois mieux que PPO depuis zéro avec le curriculum de départ : c'est le meilleur résultat d'un agent entraîné en phase 3. Il reste sous les 71 % du modèle de phase 2 non réentraîné et sous le seuil de 80 %.
- Le curriculum avance peu (niveau 0 à 0,6) : à un niveau donné, il faut réussir 80 % des vols, y compris ceux où l'agent reprend la main à 3 m, en plein freinage du PD sur un pont qui bouge. Ces passations basses sont peut-être plus dures qu'un vol entier.

| Campagne `phase3-jumpstart-transfert` (jump start depuis le modèle de phase 2, passation au plus bas à 10 m) | Réussite au contrat |
|---|---|
| Graines 0, 1, 2, 3 | 37, 56, 32, 46 % |
| Moyenne | **43 % ± 10 %** |

- Le jump start n'empêche pas l'oubli : le modèle part de 71 % et finit vers 40 %, comme les autres transferts. Le curriculum reste au niveau 0-0,1.

**Campagne combinée** (`phase3-combine`) : jump start depuis zéro (passation au plus bas à 10 m), récompense de contact (`w_deck_tilt=20`, `w_deck_omega=5`, `w_drift=2`, `w_touch=15`), moins de bruit d'exploration (écart-type 0,37, poussée 0,2), meilleur modèle choisi au nombre de poses sur 40 vols fixes.

| Graines 0, 1, 2, 3 | Moyenne |
|---|---|
| 56, 64, 41, 33 % | **48 % ± 14 %** (jump start seul : 51 % ± 9 %) |

- Aucun gain mesurable sur le jump start seul. À 1,2 M de pas, la combinée était même en retard (0 à 12 % aux évaluations, contre 0 à 45 %) : le bruit réduit dès le départ freine l'exploration. Elle rattrape ensuite.
- Trois changements à la fois : on ne peut pas dire si la récompense de contact aide et si le bruit gêne, ou si rien n'a d'effet.

**Étape 13** : avec un critique séparé, un réseau plus large ou des retours normalisés, PPO entraîné en phase 2 seulement fait **95 à 99 %** en phase 3 sans réentraînement. Voir les notes de l'[étape 13](#étape-13--ce-qui-fait-apprendre-ppo-networkspy-trainpy-suitespy).

## Campagnes d'expériences ([`campaign.py`](src/rocket_mathis/experiments/campaign.py))

Une commande enchaîne tous les runs d'une suite, plusieurs en parallèle, et résume les résultats (moyenne ± écart-type sur les graines). Relancer la même commande reprend là où elle s'est arrêtée.

| Suite | Runs | Contenu |
|---|---|---|
| `principal` | 6 | PPO, réseau `grouped` et MLP de SB3, graines 0 à 2 |
| `ablations` | 9 | PPO `grouped` sans repère de cap, sans cône, sans curriculum, graines 0 à 2 |
| `algos` | 6 | SAC (`grouped`, MLP) et TD3 (`grouped`), 1 M de pas, graines 0 et 1 |
| `nuit` | 21 | les trois, les plus importants d'abord |

```bash
uv run python -m rocket_mathis.experiments.campaign nuit --dry-run      # liste des runs, sans rien lancer
uv run python -m rocket_mathis.experiments.campaign nuit --jobs 3       # lance ou reprend (≈ 5 h avec 3 runs en parallèle)
uv run python -m rocket_mathis.experiments.campaign nuit --summary      # tableau : runs/campagnes/nuit/resume.md
```

`--jobs` : nombre de runs en parallèle (chaque PPO utilise `--n-envs` cœurs). Pendant la campagne, l'interface MLflow est sur http://127.0.0.1:5000, et l'ordinateur ne se met pas en veille. Sur le PC Windows, les campagnes se lancent par [`scripts/windows`](scripts/windows) (tâche planifiée, indépendante de la session SSH). Toutes les suites sont dans [`suites.py`](src/rocket_mathis/experiments/suites.py).

## Suivi des expériences

Chaque entraînement écrit dans WandB (en ligne après `uv run wandb login`, dans le projet `rocket-landing-rl` de l'équipe, groupe `mathis` ; sinon hors ligne, à envoyer avec `wandb sync`) et dans MLflow, avec le suivi commun de [`rocket_common`](../../common/README.md). Sans `.env`, MLflow est local (`runs/mlflow.db`) ; le serveur partagé de l'équipe se règle comme expliqué dans ce README commun.

## Notes

### Étape 1 : la scène ([`scene.xml`](src/rocket_mathis/sim/assets/scene.xml))

- Fusée : un corps rigide libre, 1 000 kg (réservoir 700, moteur 200, jambes 4 × 25). Centre de masse 1,5 m sous le milieu.
- Seuls les 4 pieds doivent toucher le pont, tout autre contact sera un crash.
- Barge : position imposée par le code, prête pour la phase 1 (voir le correctif de la phase 1).
- Pas de 2 ms : pose stable sur 4 pieds, redressement après un contact incliné. 5 s simulées ≈ 15 ms.

### Étape 2 : le moteur ([`engine.py`](src/rocket_mathis/sim/engine.py))

- `Engine.apply(data, poussée, tuyère)` en unités physiques (N, rad), bornées par le contrat (19 620 N, ± 10°). Depuis l'étape 8, une commande par décision suffit (actionneurs MuJoCo).
- Poussée appliquée au pivot de la tuyère, 3,85 m sous le centre de masse : une tuyère positive fait tourner la fusée autour de −x ou −y.
- Vérifié : vol stationnaire à T = m·g, +1 g à pleine poussée, couple conforme au calcul.
- Piège MuJoCo : pour orienter la tuyère et la flamme à la volée, il faut remettre `geom_sameframe` à 0.

### Étape 3 : l'environnement ([`env.py`](src/rocket_mathis/env/landing_env.py), [`config.py`](src/rocket_mathis/env/config.py))

- `RocketLandingEnv(MujocoEnv)`, enregistré sous `rocket_mathis/RocketLanding-v0`. Tous les paramètres du contrat sont dans `EnvConfig` (`phase=1` : barge mobile).
- Observation de 26 valeurs (21 à l'origine, voir l'étape 6), action de 3 valeurs dans [−1, 1] : détail en tête de `env.py`. Une action nulle donne poussée = poids.
- Position mesurée au bas des pieds : altitude 0 = posée.
- Fins d'épisode du contrat dans `info["outcome"]`, avec la vitesse et l'inclinaison au premier contact.
- `check_env` passe, même graine = même épisode. Sur un cœur, à poussée constante, environ 2 000 décisions/s. La physique MuJoCo ne prend que 12 % du temps, le reste est du Python exécuté à chaque sous-pas. Remplacer `np.cross` par les fonctions C de MuJoCo (`mju_cross`…) a rendu l'environnement ×2,6 plus rapide, à trajectoires identiques.

### Étape 4 : récompense et PD ([`baseline_pd.py`](src/rocket_mathis/control/pd.py), [`evaluate.py`](src/rocket_mathis/evaluation/evaluate.py))

- Récompense d'origine : guidage `γ·Φ(s') − Φ(s)` avec Φ = 0 en fin d'épisode, puis +100 (+50 au centre) ou −100, γ = 0,995. Refaite à l'étape 6.
- Vérifié en test : la somme actualisée du guidage vaut exactement −Φ(s0). Le guidage ne favorise donc aucune trajectoire.
- PD : vitesse de descente proportionnelle à l'altitude, PD horizontal qui donne l'inclinaison voulue, PD d'attitude qui donne la tuyère. Il ne lit que l'observation.
- Le PD réussit 100 % en phase 0, contre 0 % au hasard (retour moyen 244 contre −4).
- Correction de l'environnement : « pied posé » = moins de 1 cm du pont, et non plus un contact strict. Sinon, une fusée posée droite sur 3 pieds, le quatrième à 2 mm, n'était jamais déclarée posée.

### Correctif phase 1 : la barge mobile

- La barge n'est plus un `mocap`, qui se téléportait sans que le frottement entraîne la fusée. C'est maintenant un corps de 1 000 t sur deux glissières, dont la vitesse est imposée à chaque sous-pas. Elle est déclarée après la fusée, pour que `qpos[0:7]` reste la fusée.
- La vitesse visée suit le processus d'Ornstein-Uhlenbeck, tiré une fois par décision. La barge la rejoint avec une accélération ≤ 0,5 m/s². Sans cette limite, le bruit tiré tous les 2 ms donnait des à-coups de plus de 20 m/s² qui renversaient la fusée posée.
- Le PD passe de 31 % (puis 11 %) à 100 % en phase 1.

### Étape 6 : refonte ([`config.py`](src/rocket_mathis/env/config.py), [`env.py`](src/rocket_mathis/env/landing_env.py))

Diagnostic des étapes 5 et des autres membres : tout marche à 5 m, rien à 100 m. Les commandes suffisent (le PD se pose à 100 % sans RCS) ; c'est ce que l'agent voit de la récompense depuis le haut qui manque.

| Problème | Correction |
|---|---|
| Myopie : γ = 0,995 à 20 Hz, horizon ≈ 10 s, l'atterrissage (19 s) ne pèse que 15 % au départ | 10 Hz et γ = 0,998 : horizon ≈ 50 s, l'atterrissage pèse ≈ 68 % |
| Φ voulait une vitesse nulle partout, en contradiction avec la distance | Φ suit un champ de vitesse de référence : descente ∝ altitude (≤ 15 m/s), rappel horizontal vers l'axe (≤ 6 m/s), comme le PD (Gaudet et al. 2020) |
| Tous les échecs à −100 : aucun signal « presque réussi » | Atterrissage dur de −50 (à 2 m/s) à −100 (à 7 m/s et plus) |
| Planer jusqu'au temps écoulé ne coûtait rien | Temps écoulé = échec à −100, temps restant dans l'observation (Pardo et al. 2018) |
| Derniers mètres illisibles (1 m = 0,01) | Observation : altitude en échelle log, écart à la vitesse de référence |

Curriculum : la moitié des départs dans la tranche haute [d − 0,1, d], l'autre entre 0 et d ; on monte de niveau sur la seule tranche haute (sinon les départs faciles gonflent la réussite). L'évaluation finale se fait toujours sur la tâche du contrat, même avec `--set`.

Retirés : variantes v1 à v5, coût par pas (remplacé par l'échec au temps écoulé), curriculum par paliers.

Essais courts du 29/11, avant le correctif du curriculum (niveaux donc surestimés) : TD3 atteint la difficulté 0,3 en 117 000 pas (73 % posées), SAC 60 % au niveau 0 en 150 000 pas, PPO 0,4 en 1,1 M pas. En v5 au même nombre de pas : TD3 22 % et SAC 40 % au niveau 0, PPO 0,1 à 844 000 pas. Contrat : 0 % partout, aucun n'a vu de départ à 80–120 m. Le PD reste à 100 % en phases 0 et 1 à 10 Hz (précision 0,32 m et 1,18 m).

PPO après 1,5 M de pas (niveau 0,4), sur les 100 départs du contrat : **1 posé**, 62 à l'eau, 36 hors zone. Le premier atterrissage depuis un départ du contrat. Diagnostic : la descente est apprise, pas le guidage horizontal. Après 3 s, l'agent ne va vers le pont que dans ~50 % des cas ; parti à 20 m du pont, il finit à 42 m (eau) ou 92 m (hors zone), en 9 s de vol seulement.

| PPO, difficulté 0,4 (~50 m) : eau, hors zone, posée | PPO, départs du contrat : posée (10 087), eau, hors zone |
|---|---|
| ![PPO 0,4](docs/captures/etape-6/ppo-difficulte-04.gif) | ![PPO contrat](docs/captures/etape-6/ppo-contrat.gif) |

**Cône d'approche et repère de cap** (29/11, commit c1b6933). Deux corrections du guidage horizontal :
- vitesse de référence : la descente ralentit puis s'arrête tant que la fusée est hors d'un cône centré sur le pont (pente 1,5, rayon 2 m) ;
- observation exprimée dans le repère de cap de la fusée : la même situation se lit pareil quel que soit le roulis au départ.

Avec le curriculum corrigé, PPO atteint le départ du contrat en 881 000 pas et se pose **100 fois sur 100** (phase 0), puis **99 sur 100** sur la barge mobile, qu'il n'a jamais vue. Ces trois changements ont été faits ensemble : les ablations (`--set heading_frame=false`, `--set cone_slope=0`) restent à faire pour savoir lequel compte.

TD3 n'en profite pas : il atteint 95 % au niveau 0, monte à 0,2 en 32 000 pas, puis apprend à planer jusqu'au temps écoulé (100 départs du contrat sur 100 finissent en temps écoulé). Élargir le cône à 5 m ne change rien : ce n'est pas la cause. Autre graine : même scénario (80 % au niveau 0,1, puis déclin et vol stationnaire). Sans repère de cap : TD3 oscille (de 84 % à 28 %, puis remonte à 79 %) sans s'effondrer, atteint 0,2 en 133 000 pas, 1 posé sur 100 au contrat. TD3 est instable dans les deux cas ; le repère de cap semble l'aggraver (2 effondrements sur 2, contre 0 sur 1), à confirmer sur plus de graines.

| PPO, départs du contrat : 100 / 100 | PPO, barge mobile : 99 / 100 |
|---|---|
| ![PPO contrat](docs/captures/etape-6/ppo-contrat-reussi.gif) | ![PPO phase 1](docs/captures/etape-6/ppo-phase1.gif) |

**Réseau personnalisé** (29/11, [`networks.py`](src/rocket_mathis/rl/networks.py)) : un encodeur Linear–LayerNorm–SiLU par groupe d'observations (guidage, attitude, contexte), puis une fusion, partagée par la politique et la valeur. Mêmes conditions que le MLP de SB3 (PPO, graine 0, 1,5 M pas) :

| Réseau | Paramètres | Atteint le départ du contrat | Contrat phase 0 | Précision | Phase 1 |
|---|---|---|---|---|---|
| MLP de SB3 (2 × 256) | 146 000 | 881 000 pas | 100 % | 0,64 m | 99 % (1,28 m) |
| `grouped` | 185 000 | 316 000 pas | 100 % | 0,22 m | 99 % (0,95 m) |

Une seule graine par réseau : à confirmer sur plusieurs graines avant de conclure.

### Étape 8 : actionneurs MuJoCo ([`scene.xml`](src/rocket_mathis/sim/assets/scene.xml), [`engine.py`](src/rocket_mathis/sim/engine.py), [`env.py`](src/rocket_mathis/env/landing_env.py))

Pourquoi : chaque décision faisait 25 sous-pas de 2 ms, et à chacun du Python recalculait la poussée tournée avec la fusée (`xfrc_applied`), la vitesse de la barge, le carburant et les contacts. C'est aussi ce qui empêche de simuler sur GPU (MJX, MuJoCo Warp), qui n'exécutent pas de Python dans la boucle.

- **Poussée** : trois actionneurs de force sur le site « moteur », dans le repère de la fusée ; `engine.py` fixe leurs composantes selon la poussée et la tuyère. **RCS** : trois couples sur le site « centrale ». MuJoCo les fait tourner avec la fusée, en C.
- **Barge** : un actionneur par glissière, force = masse × accélération visée, constante pendant la décision (≤ 0,5 m/s²). Sa vitesse est réimposée à chaque décision, plus à chaque sous-pas.
- **Boucle d'un bloc** : tant que la fusée ne peut pas s'approcher à moins de 1 m du pont avant la prochaine décision (son rayon, sa vitesse et l'accélération maximale compris), les 25 sous-pas partent en un appel `mj_step(nstep=25)`. Près du pont, ou si le réservoir se vide pendant la décision, on garde la boucle sous-pas par sous-pas pour les contacts et la vitesse d'impact.
- Vérifié : un test compare les deux boucles sur un vol complet (écarts d'arrondi seulement, < 1e-9). Scores sur les 100 graines du contrat, avant → après :

| Politique | Réussite | Précision | Vitesse au contact |
|---|---|---|---|
| PD, phase 0 | 100 → 100 % | 0,28 → 0,28 m | −0,64 → −0,63 m/s |
| PD, phase 1 | 100 → 100 % | 1,02 → 1,06 m | −0,60 → −0,61 m/s |
| PD à impulsions, phase 2 | 80 → 81 % | 1,48 → 1,49 m | −1,72 → −1,71 m/s |
| PD un seul allumage, phase 2 | 87 → 87 % | 1,96 → 1,94 m | −1,09 → −1,09 m/s |
| PPO phase 2 (entraîné avant) | 96 → 94 % | 1,93 → 1,89 m | −0,90 → −0,94 m/s |

Les petits écarts viennent de l'ordre des calculs : l'ancienne poussée utilisait l'orientation du sous-pas précédent, et la barge rejoint sa vitesse visée en fin de décision plutôt qu'au sous-pas près. PPO, entraîné sur l'ancienne simulation, y perd 2 vols sur 100.

| Vitesse (Mac, un cœur sauf PPO) | Avant | Après |
|---|---|---|
| Environnement seul, phase 0 | 1 019 décisions/s | **3 527** (×3,5) |
| Environnement seul, phase 2 | 813 décisions/s | **3 814** (×4,7) |
| Entraînement PPO, 8 env., phase 2 | ≈ 970 pas/s | **≈ 1 370** (×1,4) |

L'entraînement ne gagne que ×1,4 : la simulation n'est plus le goulot. Sur 8 192 pas, la collecte prend ~1,7 s et la mise à jour du réseau ~1,1 s ; le reste part dans les évaluations (40 vols tous les 20 000 à 25 000 pas, une fusée à la fois) et les échanges entre processus.

### Étape 9 : évaluations en lot ([`evaluate.py`](src/rocket_mathis/evaluation/evaluate.py), [`train.py`](src/rocket_mathis/rl/train.py), [`env.py`](src/rocket_mathis/env/landing_env.py))

Après l'étape 8, un profil de l'entraînement montrait deux pertes :

- **Les évaluations** (20 vols pour le curriculum tous les 20 000 pas, 20 vols du contrat tous les 25 000 pas, 100 à la fin) se jouaient une fusée à la fois, avec un appel au réseau par décision. `play()` joue maintenant jusqu'à 20 vols en même temps : un seul appel au réseau par décision pour tous. L'`EvalCallback` de SB3 est remplacé par `ContractEvalCallback`, qui fait la même chose (même journal `eval/…`, meilleur modèle au retour moyen) avec des graines propres, nouvelles à chaque évaluation. Les PD, qui gardent un état d'un pas à l'autre, restent joués un vol à la fois.
- **La lecture des contacts** (`_contacts`), appelée à chaque sous-pas une fois la fusée posée, construisait un ensemble Python par contact : ~47 µs par appel, plus de la moitié du temps d'une évaluation. Avec des tables précalculées : ~2,4 µs.

Résultats identiques : mêmes issues sur les 100 vols du contrat (PPO phase 2 : 94 %, un par un ou en lot ; seuls les arrondis du réseau changent, ~1e-6 m sur la précision). Un test compare les deux façons de jouer.

| Mac, PPO phase 2, 8 env., 131 000 pas (3 mesures) | Avant | Après |
|---|---|---|
| Pas par seconde (SB3) | 1 100 à 1 380 | **2 300 à 3 300** (×2,3) |
| Durée totale, évaluation finale comprise | 102 à 128 s | **47 à 67 s** (×2,1) |
| Évaluation du contrat, 100 vols de PPO | 26,7 s | **8,4 s** (×3,2) |

Le reste du temps : la collecte (aller-retour entre processus à chaque décision) et la mise à jour du réseau (~1,1 s pour 8 192 pas, un seul thread). Pour aller plus loin, il faut les deux sur GPU (étape suivante, MJX ou MuJoCo Warp).

### Étape 11 : vagues du contrat et jambes amorties ([`scene.xml`](src/rocket_mathis/sim/assets/scene.xml))

**Bascule du pont ± 2,1° par axe** (validé en groupe, [PR #8](https://github.com/Hugo-Rodrigues-Dev/rocket-landing-rl/pull/8)). Avec ± 3° en tangage et ± 3° en roulis, le pont penchait jusqu'à 4,2° : sur les vidéos, la fusée posée tanguait au point de ne plus se stabiliser. Mesures avant la décision (100 graines du contrat, jambes rigides) :

| Vagues | PD à un seul allumage | PPO de phase 2, non réentraîné |
|---|---|---|
| aucune | 95 % | 95 % |
| ± 1°, houle ± 0,5 m | 96 % | 95 % |
| ± 2°, houle ± 0,5 m | 95 % | 83 % |
| ± 3°, houle ± 0,5 m | 90 % | 71 % |
| ± 3°, sans houle | 92 % | 66 % |

C'est la bascule qui gêne, pas la houle. À ± 3°, les échecs étaient des fusées qui touchaient le pont puis basculaient 6 à 8 s plus tard, après s'être balancées ; celles qui réussissaient tanguaient jusqu'à 5,6° par rapport au pont pendant ~7 s.

**Jambes amorties.** Chaque jambe porte maintenant son pied sur un amortisseur vertical : ressort de 35 kN/m précontraint de 2 cm (la jambe reste déployée en vol), amortisseur de 6 kN·s/m (amortissement critique), 30 cm de course. Posée, chaque jambe se comprime d'environ 5 cm. Lâchée à 2 m/s : 9 cm de course et 39 m/s² au plus, contre 85 m/s² avec des jambes rigides, sans rebond.

- Un premier essai avec un vérin le long du bras ne se comprimait presque pas : le pied devait glisser sur le pont, et le frottement le bloquait (2,5 cm de course, choc inchangé).
- La masse ne change pas (25 kg par jambe). L'environnement tient compte des pieds portés par des corps enfants (contacts, rayon de la fusée pour la boucle rapide).

| 100 graines du contrat, vagues ± 2,1° | Jambes rigides | Jambes amorties |
|---|---|---|
| PD, phases 0 et 1 | 100 % | 100 % |
| PD à un seul allumage, phase 2 / phase 3 | 96 % / 95 % | 96 % / 96 % |
| PD à impulsions, phase 2 / phase 3 | 81 % / 73 % | 82 % / 75 % |
| **PPO de phase 2, en phase 2** | 94 % | **98 %** |
| **PPO de phase 2, en phase 3** (non réentraîné) | 81 % (13 basculements) | **91 %** (3 basculements) |
| PPO entraîné en phase 3 avec jump start (4 graines, à ± 3°) | 59, 68, 58, 71 % | 64, 78, 63, 79 % |
| PPO de la campagne combinée (4 graines, à ± 3°) | 69, 66, 46, 43 % | 75, 75, 51, 50 % |

- Les jambes amorties suppriment l'essentiel des basculements après le contact : de 13 à 3 pour le modèle de phase 2 en phase 3. Les PD, qui touchent déjà proprement, n'y gagnent presque rien.
- Il reste surtout des atterrissages durs (vitesse verticale > 2 m/s au premier contact), que l'amortissement ne change pas : c'est la règle du contrat, mesurée avant le contact.
- **La phase 3 est validée par PPO (91 %)**, avec un modèle entraîné en phase 2 seulement. Les modèles entraînés en phase 3 l'ont été avec des jambes rigides et des vagues de ± 3° : à réentraîner dans ces conditions.

**Réentraînement en phase 3 dans ces conditions** (`campaign phase3-jambes` : jump start depuis zéro, 4 graines, 3 M de pas) :

| Graines 0, 1, 2, 3 | Moyenne | Avant (jambes rigides, ± 3°) |
|---|---|---|
| 82, 67, 70, 49 % | **67 % ± 14 %** | 51 % ± 9 % |

- Les nouvelles conditions font gagner 16 points à l'entraînement en phase 3 ; une graine valide la phase (82 %).
- Le meilleur agent reste le modèle de phase 2 non réentraîné (91 %) : l'entraînement depuis zéro en phase 3 ne le rattrape pas en 3 M de pas. Les échecs restants sont surtout des atterrissages durs.

### Étape 12 : le PD à un seul allumage à 100 % ([`single_burn.py`](src/rocket_mathis/control/single_burn.py))

Les 4 échecs du PD en phase 2 (et les 4 de la phase 3) avaient tous le même profil : départ bas (82 à 94 m) et très décalé (20 à 30 m), fusée à l'eau à 8-10 m du centre, juste à côté du pont, **avec 7 à 18 kg de carburant**. Ce n'était donc pas une limite physique.

- **Cause.** L'allumage « latéral » (brûler assez tôt pour rejoindre l'aplomb du pont) n'était permis que si le **seul freinage vertical** demandait déjà 62 % de poussée, pour ne pas freiner trop fort avec la poussée minimale. Avec un départ bas et lent, cette condition arrive tard : la fusée allumait vers 73 m, partait d'abord dans le mauvais sens (inclinaison de départ pas encore redressée par les RCS) et n'avait plus le temps de revenir.
- **Correction.** Moteur incliné, l'excédent de poussée minimale part sur le côté au lieu de freiner : on compte maintenant la poussée d'une accélération latérale de `lateral_accel` en plus du freinage vertical (`lateral_thrust_budget`). La fusée allume plus tôt quand l'écart l'exige.
- Essais écartés : ne plus annuler la vitesse latérale loin du pont (`settle_height` seulement au-dessus du pont) fait toucher la fusée en glissant (6 basculements de plus) ; allonger la marge d'orientation (`attitude_delay`) ne change rien.
- Réglage choisi sur les graines 20 000 à 20 199 (98,5 → 99,5 % en phase 2, 98 → 99 % en phase 3 ; les 3 échecs restants sont 2 réservoirs vides sur les départs les plus durs et 1 fusée qui glisse encore au temps limite).

| 100 graines du contrat | Avant | Après |
|---|---|---|
| Phase 2 | 96 % (4 à l'eau), 14,4 kg restants | **100 %**, 12,2 kg restants |
| Phase 3 | 96 % (3 à l'eau, 1 crash) | **100 %**, 11,8 kg restants |

Le PD à impulsions (phases 0 et 1 : 100 %) n'est plus la référence des phases 2 et 3 : il rallume sans cesse et ses échecs sont des atterrissages durs (82 et 75 %).

### Étape 13 : ce qui fait apprendre PPO ([`networks.py`](src/rocket_mathis/rl/networks.py), [`train.py`](src/rocket_mathis/rl/train.py), [`suites.py`](src/rocket_mathis/experiments/suites.py))

Conditions de l'étape 11 (bascule ± 2,1°, jambes amorties), phase 2 depuis zéro, 3 M de pas, 100 vols du contrat par graine.

**Point de départ** (campagne `jambes`, réglages inchangés) : **90 % ± 4 %** sur 4 graines (94, 93, 86, 87 %), atteint en 495 000 pas en moyenne.

**Réentraîner en phase 3 fait toujours oublier** (même campagne : transfert depuis le modèle de phase 2, critique échauffé 300 000 pas, `--lr 1e-4`, curriculum au niveau 1). Les 4 graines finissent à 91 % avec des statistiques identiques : le meilleur modèle retenu est partout celui de départ. Les courbes W&B (graine 0) montrent pourquoi :

| Pas | 0-300 k (critique seul) | 450 k | 1 M | 2 M | 3 M |
|---|---|---|---|---|---|
| Évaluation sans bruit (40 vols) | 97,5 % | 75 % | 57 % | 27 % | 60 % |
| Vols d'entraînement, avec bruit | 49 % | 39 % | 18 % | 30 % | 41 % |
| Écart-type du bruit des actions | 0,91 | 0,91 | 0,94 | 1,02 | 1,09 |
| KL entre deux politiques successives | 0 | 0,034 | 0,043 | 0,034 | 0,040 |

- PPO optimise la politique bruitée, qui ne réussit que la moitié des vols, et non la politique sans bruit, excellente : il corrige la moyenne pour des échecs dus au bruit.
- Le bonus d'entropie fait grandir le bruit tout au long de l'entraînement.
- Chaque mise à jour déplace trop la politique (KL de 0,035 à 0,05, contre ~0,01 habituellement pour affiner).
- Le critique n'a pas convergé après l'échauffement (erreur de valeur de 300 à 450, inchangée à la fin).

Pistes, non testées : bruit réduit dès le départ et sans bonus d'entropie (`--log-std -1.5 --ent-coef 0`), mises à jour bornées (`target_kl` de SB3), échauffement plus long.

**Campagne `concepts`** : un seul changement par configuration, par rapport aux réglages de `jambes`. Arrêtée à 12 runs sur 20, les résultats étant déjà nets.

| Changement | Option | Graines | Réussite | Précision | Carburant restant | Pas pour atteindre le contrat |
|---|---|---|---|---|---|---|
| *Aucun (campagne `jambes`)* | | *94, 93, 86, 87 %* | *90 % ± 4 %* | *2,11 m* | *11,6 kg* | *495 000* |
| **Politique et critique séparés** | `--arch grouped-separe` | 99, 100 % | **99,5 %** | **0,76 m** | 14,9 kg | 760 000 |
| **Réseau plus large et plus profond** | `--arch grouped-large` | 100, 99 % | **99,5 %** | 1,99 m | 13,4 kg | 690 000 |
| **Retours normalisés** | `--normalize-reward` | 97, 99 % | **98 %** | 1,24 m | 15,7 kg | **340 000** |
| Marge de freinage observée | `--set observation=v1-freinage` (étape 16 ; `obs_braking=true` avant) | 93, 85, 91 % | 90 % | 2,07 m | 8,8 kg | 547 000 |
| Hystérésis du moteur | `--set engine_hysteresis=0.2` | 92, 79, 83 % | 85 % | 2,37 m | 8,1 kg | 520 000 |

- **Le goulot était l'apprentissage, pas l'environnement.** Les trois changements qui comptent touchent le réseau ou l'échelle des retours ; les deux qui ajoutent de l'information ou modifient le moteur n'apportent rien.
- *Critique séparé* : avec l'encodeur partagé (par défaut dans PPO de SB3), les erreurs du critique, très grandes ici, déforment aussi les caractéristiques de la politique. Séparés, la politique apprend sur des caractéristiques propres : 0,76 m de précision, près de trois fois mieux.
- *Réseau large* (encodeurs de 128, fusion de 512, deux couches de tête) : même score, 1,4 fois plus lent à entraîner (55 min contre 38).
- *Retours normalisés* (`VecNormalize` sur la récompense seulement, pendant l'entraînement) : un vol réussi rapporte plus de 140, et l'erreur du critique se mesure en centaines. Mis à l'échelle, les retours rendent l'erreur du critique et les avantages plus réguliers. Le contrat est atteint 1,5 fois plus tôt.
- **C'est le premier 100 % en phase 2 d'un agent RL pur entraîné depuis zéro.**

**Les mêmes modèles en phase 3, sans réentraînement** (100 vols du contrat, ils ne voient pas le pont) :

| Modèle de phase 2 | Graine 0 | Graine 1 |
|---|---|---|
| Réglages de `jambes` (meilleur modèle) | — | 91 % |
| Critique séparé | 95 % | 98 % |
| Réseau large | 97 % | **99 %** |
| Retours normalisés | 98 % | **99 %** |

Un meilleur pilote de phase 2 encaisse aussi les vagues : 95 à 99 %, contre 91 % et un seuil de 80 %.

**Modèle de démo.** Les 10 meilleurs modèles (`concepts` et `combinee`) rejoués sur 500 vols par phase, graines 30 000 à 30 499 (jamais vues, ni à l'entraînement ni au contrat) :

| Modèle | Phase 2 | Phase 3 | Précision | Durée du vol | Stabilisation (phase 3) | Allumages |
|---|---|---|---|---|---|---|
| **Critique séparé, graine 1** | **100 %** (500/500) | **98,6 %** | **0,70 m** | 9,6 s | **1,0 s** | 14 |
| Réseau large, graine 1 | 98,4 % | 97,8 % | 1,90 m | 9,4 s | 1,8 s | 6 |
| Réseau large, graine 0 | 99,4 % | 97,6 % | 2,31 m | 9,9 s | 2,5 s | 11 |
| Retours normalisés, graine 1 | 98,4 % | 97,0 % | 1,34 m | 8,7 s | 1,5 s | 9 |
| Combinée (4 graines) | 96,8 à 98,6 % | 94,0 à 97,6 % | 1,1 à 2,0 m | 9,5 à 11,3 s | 1,2 à 2,1 s | 22 à 35 |

Le modèle retenu ([`ppo-separe-phase2.zip`](models/ppo-separe-phase2.zip)) fait aussi 100 % en phase 2 et 98 % en phase 3 sur les 100 vols du contrat. Pour le voir voler :

```bash
uv run mjpython -m rocket_mathis.viz.watch players/mathis/models/ppo-separe-phase2.zip --phase 3
```

**Les trois ensemble** (campagne `combinee`, `--arch grouped-large-separe --normalize-reward`, 4 graines, 60 min par run) :

| Graines 0, 1, 2, 3 | Moyenne |
|---|---|
| Phase 2 : 98, 96, 99, 98 % | **98 % ± 1 %** (précision 1,56 m, 625 000 pas pour atteindre le contrat) |
| Phase 3, sans réentraînement : 98, 95, 93, 99 % | **96 % ± 3 %** |

- Les gains ne s'additionnent pas : chaque option seule atteint déjà le plafond du contrat. La combinée est surtout très régulière (aucune graine sous 96 % en phase 2).
- Elle rallume beaucoup plus : 26 allumages par vol, contre ~10 pour chaque option seule.

**Ablation** (campagne `ablation-combinee` : on retire une des trois options à la fois, 4 graines, 100 vols du contrat) :

| Configuration | Phase 2 | Phase 3, sans réentraînement | Précision | Pas pour atteindre le contrat | Durée par run |
|---|---|---|---|---|---|
| Les trois (`combinee`) | 98 % ± 1 % | 96 % ± 3 % | 1,56 m | 625 000 | 60 min |
| **Sans réseau large** (séparé + normalisé) | **98 % ± 1 %** | 95 % ± 2 % | 1,35 m | **435 000** | **38 min** |
| Sans critique séparé (large + normalisé) | 97 % ± 2 % | 96 % ± 2 % | 1,31 m | 425 000 | 53 min |
| Sans retours normalisés (large + séparé) | 99 % ± 2 % | 96 % ± 5 % | 1,36 m | 625 000 | 59 min |

- Les quatre configurations se valent : aucune option n'est indispensable dès que deux sont là, et chacune seule fait déjà 98 à 99,5 % (campagne `concepts`).
- **Le réseau large ne sert à rien** et coûte 40 à 55 % de temps d'entraînement en plus. On garde le réseau de base, avec critique séparé et retours normalisés : c'est la configuration de la campagne `un-allumage`.
- Les retours normalisés font atteindre le contrat plus tôt (425 000 à 435 000 pas, contre 625 000 sans eux).

### Étape 14 : un seul allumage et un atterrissage efficace ([`landing_env.py`](src/rocket_mathis/env/landing_env.py), [`reward.py`](src/rocket_mathis/env/reward.py), [`config.py`](src/rocket_mathis/env/config.py))

Les agents de l'étape 13 se posent presque toujours, mais en pulsant : 9 allumages par vol en moyenne. Rien ne l'interdisait : le contrat permet de rallumer, et la récompense ne compte que le carburant brûlé. Pulser permet même de doser une poussée moyenne sous la poussée minimale (60 %, plus que le poids). Objectif : se poser comme un Falcon 9, en un seul allumage, vite, sans gaspiller et en se stabilisant tout de suite.

**Mesures** (nouvelles, dans `evaluate` et les résumés de campagne, sur les vols réussis) : durée du vol jusqu'au premier contact, puis du contact à la fusée immobile. Point de départ, 100 vols du contrat (10ᵉ percentile, médiane, 90ᵉ percentile) :

| Phase 2 | Posées | Durée du vol | Stabilisation | Carburant restant | Allumages |
|---|---|---|---|---|---|
| PD à un seul allumage | 100 % | 8,8 · 9,9 · 10,7 s | 0,1 · 0,4 · 1,6 s | 9 · 12 · 16 kg | 1 |
| PPO, retours normalisés (étape 13) | 99 % | **7,6 · 8,7 · 10,4 s** | 0,2 · 0,7 · 1,9 s | **10 · 16 · 20 kg** | 6 · 9 · 13 |
| PPO, réglages d'avant l'étape 13 | 98 % | 11,5 · 12,4 · 13,2 s | 0,3 · 2,0 · 3,5 s | 1 · 4 · 7 kg | 11 · 14 · 18 |

- Le meilleur agent vole déjà plus vite que le PD et garde plus de carburant, malgré ses rallumages : le PD allume prudemment (à 80 % de poussée demandée), l'agent plus tard et plus fort.
- En phase 3, mêmes valeurs, sauf la stabilisation de l'agent : 1,7 s en médiane (0,3 à 3 s), le pont qui bascule le fait davantage osciller après le contact.

**Un seul allumage** (`single_burn=true`) : une contrainte du moteur, pas une pénalité. Une fois allumé, il tourne jusqu'au contact, au moins à la poussée minimale (une commande sous 0 la donne), comme le landing burn d'un booster. Une pénalité par allumage serait un compromis à régler, que l'agent pourrait juger rentable de payer.

- L'agent sait si le moteur tourne : le carburant observé passe sous 1 au premier allumage. Aucune observation n'est ajoutée (une nouvelle valeur après celles du pont aurait cassé le passage des modèles de phase 2 à la phase 3).
- C'est un choix plus strict que le contrat, gardé par `contract()` : les évaluations et le choix du meilleur modèle se font avec la contrainte.
- Avec la contrainte, le PD à un seul allumage fait 100 % en phase 2 et 97 % en phase 3 (il coupait parfois quand la fusée remontait). Le modèle de l'étape 13, qui pulse, tombe à **20 %** : il faut réentraîner.

**Bonus d'efficacité** (`w_quick`, `w_settle`), versés **seulement si la fusée est posée** : rater n'est jamais plus rentable que se poser lentement. Ils restent petits (+10 chacun, contre +100 à +150 pour un atterrissage) : la réussite d'abord, l'efficacité pour départager.

- Vol court : bonus plein si le premier contact arrive avant 6 s, nul après 14 s (échelle choisie sur les mesures ci-dessus).
- Stabilisation rapide : bonus plein si la fusée est immobile dès le contact, nul après 3 s. Moteur et RCS sont coupés au contact : seule la qualité du toucher (vitesse, glissement, alignement sur le pont) la raccourcit.
- Carburant : déjà compté pendant le vol (1 par kg brûlé), et la mesure montre que ça marche (16 kg restants). Pas de terme de plus.

Vérifications : 124 tests (dont la contrainte, les mesures et les bonus) ; avec les réglages par défaut, les 320 vols de l'outil de non-régression sont identiques au bit près.

**Campagne `un-allumage`** (phase 2 depuis zéro, critique séparé et retours normalisés, 3 M de pas, 4 graines ; la phase 3 est jouée sans réentraînement, toujours avec un seul allumage) :

| Configuration | Phase 2 (graines 0 à 3) | Phase 3 | Durée du vol | Stabilisation | Carburant restant | Vitesse au contact | Allumages |
|---|---|---|---|---|---|---|---|
| Contrainte seule | 92, 72, 93, 89 % → **86 % ± 10 %** | 85, 71, 93, 92 % | 8,4 s | 1,22 s | 17,7 kg | −1,54 m/s | **1** |
| Contrainte + bonus | 93, 89, 89, 93 % → **91 % ± 2 %** | 89, 83, 86, 88 % | 8,5 s | 1,07 s | 17,2 kg | −1,65 m/s | **1** |
| *PD à un seul allumage* | *100 %* | *97 %* | *9,9 s* | *0,4 s* | *12,2 kg* | *−1,0 m/s* | *1* |
| *Modèle de démo (rallume)* | *100 %* | *98 %* | *9,6 s* | *0,37 s* | *13,8 kg* | *−1,2 m/s* | *14* |

- **L'agent apprend le landing burn** : un seul allumage par vol, phases 2 et 3 validées (≥ 85 % et ≥ 80 %) en moyenne, pour 7 modèles sur 8 en phase 3.
- **Il bat le PD en durée et en carburant** : 1,5 s de moins et 5 kg de plus en réserve. Il allume plus tard et plus fort.
- **Il le paie au contact** : 1,5 à 1,7 m/s, contre 1,0 m/s pour le PD. D'où des atterrissages durs, une stabilisation trois fois plus longue (1,1 à 1,2 s contre 0,4 s), et 9 à 14 points de réussite perdus par rapport au modèle qui rallume. Sans rallumage, une erreur sur l'instant d'allumage ne se rattrape plus.
- **Les bonus rendent l'apprentissage régulier** (91 % ± 2 % contre 86 % ± 10 %, aucune graine sous 89 %) et raccourcissent un peu la stabilisation. Ils ne changent ni la durée du vol ni le carburant : la contrainte suffit à pousser vers le suicide burn.

### Étape 15 : le vent, un toucher doux et un guidage de suicide burn ([`wind.py`](src/rocket_mathis/sim/wind.py), [`config.py`](src/rocket_mathis/env/config.py))

**Vent** (phase 4, contrat) : vent moyen de 0 à 8 m/s dans une direction tirée à chaque épisode, rafales d'Ornstein-Uhlenbeck bornées à 3 m/s (elles changent en quelques secondes), traînée ½ ρ C_d A v² avec ρ = 1,225, C_d = 1, A = 10 m². Deux points que le contrat laisse ouverts, à harmoniser avec l'équipe :

- **Quelle vitesse ?** La traînée s'applique au vent **horizontal** vu par la fusée, sur son flanc (10 m², la surface de profil). Avec la vitesse totale, la chute à 15 m/s donnerait 1 400 N de traînée verticale, et changerait la dynamique de toutes les phases.
- **Où ?** Au centre de masse, sans couple. Au centre de poussée, plus haut, le vent ferait aussi basculer la fusée.

La force vaut ~100 N en médiane et 730 N au pire (0,7 m/s² sur une fusée d'une tonne). Elle reste appliquée après le contact. L'agent n'observe pas le vent : il le subit et le corrige à partir de sa vitesse. La phase 4 garde donc l'observation de la phase 3, et un modèle de phase 2 ou 3 s'y rejoue tel quel. Comme les vagues, le vent grandit avec le curriculum. Les phases 0 à 3 sont inchangées (320 vols identiques au bit près) ; 5 tests dans [`test_wind.py`](tests/sim/test_wind.py).

| 100 vols du contrat | Phase 3 | Phase 4 (vent) |
|---|---|---|
| PD à un seul allumage | 100 % | 97 % |
| PD à un seul allumage, `single_burn` | 97 % | 96 % |
| Modèle de démo (`ppo-separe-phase2.zip`), jamais entraîné ni sur les vagues ni sur le vent | 98 % | **98 %** |

**Phase 4 validée** (seuil 75 %) par un modèle entraîné en phase 2 seulement. Le vent du contrat est modéré pour cette fusée.

**Toucher doux** (`w_touch=30`) : le bonus au premier contact, selon sa qualité (sans glissement, aligné sur le pont, doux ; nulle à 2 m/s de vitesse verticale), passe de 0 à 30. Les agents de l'étape 14 touchaient à 1,6 m/s.

**Guidage d'un suicide burn.** Φ guide vers un champ de vitesse de référence qui freine à 2,5 m/s² et plafonne à 15 m/s : il pousse à freiner tôt et doucement, ce que fait un moteur qui rallume, pas un moteur à un seul allumage, qui doit tomber puis freiner fort. Variante : freinage visé de 5 m/s² (la décélération d'un allumage à 80 % de poussée, comme le PD) et plafond levé à 45 m/s. Φ laisse alors tomber la fusée tant qu'elle va moins vite que ce qu'un freinage franc peut arrêter.

**Campagne `vent`** (un seul allumage, bonus d'efficacité, toucher doux ; critique séparé, retours normalisés ; 3 M de pas, 4 graines). Les modèles entraînés en phase 2 sont rejoués sans réentraînement en phases 3 et 4, toujours avec un seul allumage :

| Configuration | Phase 2 | Phase 3 | Phase 4 (vent) | Vitesse au contact (phase 2) | Stabilisation (phase 2) |
|---|---|---|---|---|---|
| *`un-allumage`, avec bonus (étape 14)* | *91 % ± 2 %* | *87 %* | — | *−1,65 m/s* | *1,07 s* |
| **`calme`** : + toucher doux | **92 % ± 4 %** (91, 91, 97, 89) | 89 % (90, 85, 95, 85) | **92 %** (91, 89, 95, 94) | −1,58 m/s | **0,84 s** |
| `calme-profil` : + guidage de suicide burn | 87 % ± 4 % (89, 82, 89, 89) | 59 % (78, 40, 45, 74) | 60 % (80, 39, 48, 73) | −1,42 m/s | 1,18 s |
| `vent` : entraînée en phase 4 | — | — | 72 % ± 9 % (74, 84, 65, 64) | −1,79 m/s (phase 4) | 1,78 s (phase 4) |

- **Le toucher doux aide un peu** : stabilisation plus rapide (0,84 s contre 1,07 s), réussite égale ou meilleure. La vitesse au contact baisse peu en moyenne (−1,58 contre −1,65 m/s), mais une graine descend à −1,28 m/s. Un bonus de +30 ne suffit pas à le rendre doux à chaque fois.
- **Phase 4 validée avec un seul allumage** (92 % ≥ 75 %) par un modèle entraîné au calme. Le vent ne le gêne pas, il fait même mieux qu'en phase 3.
- **Le guidage de suicide burn touche plus doucement en phase 2** (−1,26 m/s sur 3 graines sur 4), **mais il s'effondre dès que le pont bouge** (59-60 %, contacts jusqu'à −6,7 m/s). Il allume plus tard et plus fort, et n'a plus de marge quand le pont monte vers lui. À écarter.
- **S'entraîner dans le vent fait moins bien que s'entraîner au calme** (72 % contre 92 % en phase 4), comme pour les vagues à l'étape 10. La bonne stratégie ici : apprendre au calme, et laisser le pilote encaisser les perturbations.

Modèle retenu, à un seul allumage ([`ppo-un-allumage.zip`](models/ppo-un-allumage.zip), `calme`, graine 2) : **97 %** en phase 2, 95 % en phase 3, **95 %** en phase 4, un allumage, −1,28 m/s au contact, stabilisé en 0,55 s, 18,9 kg de carburant restant. Il se rejoue avec la contrainte :

```bash
uv run mjpython -m rocket_mathis.viz.watch players/mathis/models/ppo-un-allumage.zip --phase 4 --set single_burn=true
```

### Étape 16 : l'observation repensée, et une version par modèle ([`env/observation/`](src/rocket_mathis/env/observation))

L'observation v1 avait grandi par ajouts successifs depuis l'étape 6. Repartir d'une feuille blanche, champ par champ, avec une question : **sert-il à décider ?**

**Retiré**

| Valeur v1 | Pourquoi |
|---|---|
| Axe x de la fusée (3) | Dans le repère de cap, il se déduit entièrement de l'axe z (une composante vaut toujours 0, les autres en découlent). Aucune information. |
| Contact des 4 pieds (4) | Moteur, RCS et tuyère sont coupés au premier contact : quand un pied touche, aucune action n'a plus d'effet. Le capteur (pied à moins de 1 cm du pont) doublait aussi l'altitude. |
| Écart à la vitesse de référence (3) | Il se déduit de la position et de la vitesse, et encode le guidage d'un moteur qui rallume (freiner tôt et doucement), contraire à un seul allumage (étape 15). |
| Position verticale linéaire (1) | Doublon de l'altitude en échelle log, plus précise près du pont. |

**Ajouté**

| Valeur v2 | Pourquoi |
|---|---|
| Allumage (2) : poussée qu'il faudrait pour s'arrêter au pont, marge pour rattraper l'écart latéral | La décision d'un vol à un seul allumage, et ce que calcule le PD pour la prendre (il fait 100 %). Une mesure, pas une consigne : l'agent apprend quoi en faire. |
| Accélération mesurée (3), comme un accéléromètre | 0 en chute libre, la poussée réelle et le vent sinon. Remplace l'empilement des observations passées : le vent, que l'agent ne voit pas, se lit dans l'écart entre ce qu'il commande et ce qu'il subit. Un vrai booster a une centrale inertielle. |
| Action précédente (3, puis 6 avec les RCS) | Pratique courante en contrôle par RL : l'agent sait ce qu'il vient de commander, ce qui aide à lisser. |
| Moteur allumé (1) | Explicite, au lieu de le deviner au carburant qui baisse (étape 14). |

**Trois blocs dans l'ordre des phases** : vol (23 valeurs, toutes les phases), propulsion (+ 5, phase 2), pont (+ 5, phase 3). Un modèle de phase 2 lit toujours les 28 premières valeurs en phase 3 ou 4, comme le modèle de démo. Les groupes de l'encodeur `grouped` suivent : guidage, attitude, commande, contexte.

**Une version par modèle.** Chaque version d'observation est une `Layout` (champs, groupes, encodage, valeurs physiques) dans [`env/observation/`](src/rocket_mathis/env/observation) : `v2` par défaut, `v1` et `v1-freinage` pour rejouer les modèles d'avant. Les tailles des versions sont toutes différentes, la taille d'un modèle désigne donc sa version : `policy_config` construit l'environnement avec la bonne (`evaluate`, `watch`, `video` le font seuls). Les nouveaux modèles `grouped` enregistrent en plus leur version dans leurs `policy_kwargs`. Les anciens modèles se rejouent sans changement (ceux de la démo compris), mais ne se réentraînent pas en v2.

Les PD et la visualisation lisent des valeurs physiques (position, axes, vitesses) que chaque version reconstruit : ils marchent avec toutes. Deux changements de comportement, voulus :

- Au contact, la tuyère revient au neutre, comme le moteur et les RCS déjà coupés.
- Les PD ne coupent plus le moteur sur le capteur de pied (à 1 cm du pont) : l'environnement le coupe au vrai contact. 27 vols de référence sur 240 changent d'au plus une décision, aucune issue ne change ; PD toujours à 100 % (phases 0 à 3) et 97 % (phase 4).

Les 80 vols de référence des modèles PPO restent identiques au bit près. 153 tests, dont 10 pour la v2 ([`test_observation.py`](tests/env/test_observation.py)) : tailles, ordre des blocs, valeurs physiques identiques à la v1, accéléromètre, action précédente, allumage, anciens modèles rejoués avec leur version, PD identiques dans les deux versions.

**Exploration** (`--sde`) : gSDE ([Raffin et al. 2022](https://proceedings.mlr.press/v164/raffin22a.html)), un bruit d'exploration qui dépend de l'état et ne change que tous les 4 pas, réglages de rl-baselines3-zoo pour le contrôle continu. Avec un seul allumage, une action bruitée qui allume le moteur trop tôt est irréversible ; un bruit lissé dans le temps devrait moins le faire.

**Campagne `observation`** (configuration de `vent/calme` : un seul allumage, bonus, toucher doux ; phase 2, 3 M de pas, 4 graines) :

| Candidat | Graines (contrat, phase 2) | Moyenne |
|---|---|---|
| **v1** (`vent/calme`) | 91, 91, 97, 89 % | **92 %** |
| v2 | 77, 69, 65, 61 % | 68 % |
| v2 + bruit réduit sur la poussée | 82, 86, 72, 77 % | 79 % |
| v2 + gSDE | 61, 34, 19, 32 % | 37 % |

- **La v2 fait nettement moins bien que la v1** (68 % contre 92 %). Plusieurs changements à la fois : on ne peut pas dire lequel coûte. Suspect principal : l'écart à la vitesse de référence, retiré. Le guidage de la récompense (Φ) se calcule justement sur cet écart ; sans lui, le critique doit recalculer seul la vitesse de référence (cône d'approche compris) pour estimer la valeur. « Redondant » pour la politique ne l'est pas pour l'apprentissage. Prochaine étape : la v2 avec cet écart remis, puis retirer un changement à la fois.
- **gSDE fait beaucoup moins bien** (37 %) : avec ses réglages de rl-baselines3-zoo, l'exploration est trop faible au départ (écart-type ~0,14) pour découvrir l'atterrissage. Non retenu.
- **Moins de bruit sur la poussée aide** (+ 11 points sur la v2) : un allumage bruité au mauvais moment est bien irréversible. À essayer avec la v1.
- La règle fixée à l'avance a retenu **la v1**. Le code garde la v2 (observation par défaut des nouveaux entraînements, et option `--sde`) pour la suite ; la finale l'a écartée d'elle-même.

**Finale** (`finale-v1`, chaîne de nuit sur le PC, `scripts/windows/finale.ps1`) : la v1, 6 M de pas en phase 2 (4 graines), plus 2 modèles de phase 0 (1,5 M de pas).

| Phase 2, 6 M de pas | Graine 0 | Graine 1 | Graine 2 | Graine 3 | Moyenne |
|---|---|---|---|---|---|
| Contrat, phase 2 | 86 % | 93 % | 95 % | 93 % | 92 % ± 4 % (3 M de pas : 92 % ± 4 %) |
| 500 vols jamais vus, phases 2 / 3 / 4 | 93 / 90 / 91 % | 94 / 92 / 91 % | **99 / 99 / 98 %** | 95 / 95 / 92 % | |

- **Doubler l'entraînement ne change pas la moyenne** (92 % dans les deux cas) : à 3 M de pas, l'apprentissage avait déjà plafonné. L'écart vient des graines.
- **La graine 2 est nettement au-dessus**, et c'est le modèle final : 98,7 % en moyenne sur 1 500 vols jamais vus, contre 95,9 % pour le meilleur modèle précédent à un seul allumage (`ppo-un-allumage.zip` : 98,0 / 94,4 / 95,4 %), surtout en phases 3 et 4. Il se stabilise deux fois plus vite au contact (0,38 s contre 0,55 s en phase 2).
- Au contrat : 95 / 96 / 95 % en phases 2, 3 et 4, un seul allumage, 17,5 kg de carburant restant. Rejoué sur le Mac, la phase 4 donne 96 % (un vol d'écart avec le PC : arrondis de calcul entre machines).
- Phase 0 : les deux graines font 100 % sur 500 vols jamais vus en phases 0 et 1.

Les règles de choix sont dans [`selection.py`](src/rocket_mathis/experiments/selection.py), testées, et écrites avant de voir les résultats : la configuration (meilleure moyenne ; à moins de 2 points, la plus régulière ; puis la plus simple), puis le modèle (meilleure réussite sur 500 vols jamais vus par phase). Le contrat ne sert qu'au score final.

### Étape 17 : une dernière campagne, et le modèle final reste le même

**Campagne `derniere`** : ce que les campagnes avaient retenu, ensemble. Observation v1, bruit réduit sur la poussée (écart-type 0,2), 3 M de pas, **8 graines**, sélection sur 500 vols jamais vus par phase.

| | Contrat, phase 2 (8 graines) | Meilleure graine, 1 500 vols jamais vus (phases 2 / 3 / 4) | Contact | Stabilisation |
|---|---|---|---|---|
| `derniere` | 92 % ± 2 % (89 à 94 %) | 95,3 % (95,8 / 95,0 / 95,0 %) | −1,18 m/s | 0,52 s |
| Finale (modèle final) | 92 % ± 4 % (86 à 95 %) | **98,7 %** (98,8 / 99,0 / 98,4 %) | −1,30 m/s | 0,38 s |

- Le bruit réduit sur la poussée fait **apprendre plus vite** (les départs du contrat vers 0,8 M de pas au lieu de 1,3 M) et **plus régulièrement** (aucune graine sous 89 %), et touche plus doucement. Il ne relève pas le plafond : 92 % en moyenne, comme toutes les configurations à un seul allumage.
- Aucune des 8 graines n'atteint la meilleure graine de la finale : **le modèle final reste [`ppo-final-phase2.zip`](models/ppo-final-phase2.zip)**, comme prévu par la règle fixée avant la campagne.
- Ce qui limite encore : les chutes à l'eau à côté du pont (départs très décalés, rattrapage latéral au moteur seul), qui sont la majorité des échecs restants.
