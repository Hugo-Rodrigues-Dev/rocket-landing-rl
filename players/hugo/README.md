# Hugo

Environnement et agents de Hugo. Le [contrat](../../CONTRACT.md) définit les scénarios et leur évaluation.

Le [guide pas à pas](GUIDE.md) explique le code actuel, les outils, la boucle d'apprentissage et les tests et rejeux prévus à chaque étape.

Pour l'expérience sur les départs complets, voir la [comparaison PPO/SAC par phase](comparaisons/README.md).
Les réglages des deux algorithmes vivent dans `algorithms.py`. Ils partagent le simulateur `env.py`,
le protocole `landing_experiment.py`, l'entraînement `train_landing.py` et l'évaluation `evaluate_landing.py`.
Le registre `phases.py` choisit le simulateur, les graines de développement et le seuil de la phase.

## Voir la phase 1, barge mobile

```powershell
$env:PYTHONPATH = (Resolve-Path players/hugo/src).Path
& .\players\hugo\run.ps1 demo_3d --mode compare --phase 1 --seed 7300
```

**F** fait défiler les phases 0, 1 et 2 dans le visualiseur. Chaque changement
ouvre la scène de la phase sélectionnée et recommence le vol. **P** lance le vol ; **D** alterne
les deux départs de démonstration si tu veux comparer un autre scénario. En phase 1, l'affichage
ajoute la dérive et la vitesse du pont. La vitesse horizontale de la fusée y est relative au pont.

Dans le mode comparaison, le **panneau à la souris** s'ouvre à côté de MuJoCo. Fais glisser le
curseur pour choisir les décisions apprises. La fusée revient au même état initial, en pause.
Sélectionne PPO ou SAC avec `2` ou `3`, puis lance le vol avec `P` ou le bouton **Lecture / pause**.
`V` / `B` déplacent aussi le curseur d'une sauvegarde à l'autre dans la phase courante.
`F` change le scénario physique et recharge les modèles de l'autre phase.
Utilise `--keyboard-only` pour afficher uniquement la fenêtre MuJoCo.

La phase 1 étend la scène avec deux glissières dans `assets/barge.xml`. `phase1_env.py` leur
donne une vitesse réelle dans MuJoCo. Ainsi, les pieds frottent contre une surface en mouvement.
Voir la [fiche de phase 1](comparaisons/phase-1.md) pour les limites physiques et les résultats.

## Voir la phase 2, barge mobile et carburant

```powershell
& .\players\hugo\run.ps1 demo_3d --phase 2 --mode gimbal
```

La démo commande 65 % de poussée. La jauge affiche le carburant en kilogrammes,
et l'affichage de la poussée indique celle effectivement appliquée. La phase 2 reprend
la barge mobile de la phase 1. Elle démarre à 1 080 kg, dont 80 kg de carburant.
La poussée entre 60 et 100 % brûle du carburant à raison de `T / (300 × 9,81)` kg/s.
Sous 60 % ou à réservoir vide, le moteur est coupé. La masse et l'inertie de la
fusée diminuent à mesure que le carburant est consommé.

Une fois le PPO phase 1 validé à 90/100 sur le test officiel, passe sa
sauvegarde à `train_direct --algo ppo --phase 2 --resume CHEMIN`.
Le transfert garde les poids appris et ajoute une entrée pour le carburant.
Les poids de cette entrée démarrent à zéro et l'optimiseur repart à neuf.
En phase 2, l'évaluation officielle exige 85 poses sur 100 et rapporte la
moyenne de carburant restant parmi les poses réussies.

### Voir et exporter la télémétrie

La flamme suit la tuyère et la poussée appliquée. Le panneau affiche la
position du pont depuis le début du vol en centimètres signés, ses vitesses
X/Y en mètres par seconde, puis le carburant restant à partir de la phase 2.
Les signes suivent les axes du monde. Tourner la caméra ne les change pas.

Une option est disponible pour enregistrer un départ déterministe en GIF
sans ouvrir le visualiseur. Un résumé JSON de même nom contient l'issue,
la durée, la distance au centre, la vitesse d'impact et la télémétrie finale.

```powershell
& .\players\hugo\run.ps1 demo_3d --mode learned --phase 0 --algo ppo --control direct --direct-level 7 --seed 10000 --model players/hugo/models/phase0-ppo-direct.zip --gif players/hugo/runs/gifs/phase0-ppo-10000.gif
```

À l'entraînement, `--gif-seed 7300` (phase 1) ou `--gif-seed 7400`
(phase 2) capture chaque nouveau `best-full.zip` sur le même départ.
Les GIF et leurs rapports se trouvent dans le sous-dossier `gifs/` du run.
En cas d'échec du rendu, l'apprentissage continue.

### Entraînement de nuit

`train_direct --night-hours 9` réserve environ neuf heures au même agent
sur ses phases successives. Après deux contrôles de développement au niveau
requis, le lanceur évalue le candidat sur les 100 départs du contrat. Seul un
checkpoint validé déclenche le transfert. La phase 2 ajoute le carburant aux
observations et initialise à zéro les poids correspondants. La chaîne se
termine après la dernière phase implémentée.

Dans un même palier, un score de 5/20 ou moins déclenche une reprise du
meilleur checkpoint. Le troisième contrôle faible consécutif arrête le run.
Avant le palier final, cette surveillance juge le palier travaillé. Au
palier final, elle utilise les départs complets à 80–120 m. Le budget de temps
est vérifié entre les blocs. Chaque phase écrit ses modèles et rapports sous
`phase-0/`, `phase-1/` ou `phase-2/` dans le dossier du run. Chaque
contrôle officiel conserve son ZIP. `best-official.json` désigne le
checkpoint le mieux classé sur les 100 départs, même sous le seuil.

### Suivre la validation de PPO en phase 1

Dans un terminal séparé, passe à `watch_ppo` le dossier de ton PPO de phase 1
lancé avec `--high-starts` ou `--cone-guidance`.

```powershell
& .\players\hugo\run.ps1 watch_ppo --run "players/hugo/runs/DOSSIER_PPO_PHASE1"
```

La surveillance attend **trois contrôles consécutifs à 18/20 ou plus** sur
les départs complets à 80–120 m. Elle teste alors une copie de `best-full.zip`
sur les 100 graines officielles, une seule fois par sauvegarde. À partir de
90/100, elle conserve les poids testés et le rapport dans `validation-phase1/`.
Ajoute `--phase2-out "players/hugo/runs/NOUVEAU_DOSSIER_PHASE2"` pour démarrer
la phase 2 avec ces poids. Le processus de phase 1 garde sa propre console
et continue jusqu'à Ctrl+C. L'option `--once` permet une vérification ponctuelle.

## Guidage par cône sans pilote

`train_direct --cone-guidance` récompense une vitesse relative orientée vers le
pont. Le cône réduit la vitesse de descente visée quand la fusée est basse et
décentrée. Après le premier contact, le coût de poussée et l'écart de vitesse
avec le pont encouragent la stabilisation. Le réseau commande le moteur à
chaque pas, y compris après le contact.

Les paliers vont de 0 à 10. À partir du palier 1, la moitié des départs
d'entraînement vient des réglages du palier courant. L'autre moitié est
échantillonnée entre les réglages faciles et le palier courant. Les contrôles
de promotion utilisent le palier courant seul. `best-full.zip` conserve le
meilleur contrôle de développement à 80–120 m, indépendamment du palier.

Un nouveau PPO utilise `gamma=0.999` à 20 Hz, proche de l'horizon obtenu
avec `gamma=0.998` à 10 Hz. Lors d'une reprise PPO, `--gamma 0.999` applique
ce réglage à la sauvegarde chargée. Les phases 0 à 2 utilisent le même
profil de guidage et les critères physiques de leur simulateur.

### Comparer avec la recette complète de Mathis

`train_mathis` charge le paquet `rocket_mathis` depuis la copie isolée de sa
branche. Il réutilise son simulateur à 10 Hz, ses observations, son curriculum
et son entraînement parallèle. La poussée demandée par le réseau reste
appliquée après le premier contact. L'évaluation conserve les critères du
simulateur de Mathis. Les modèles et le rapport sont enregistrés dans
`players/hugo/runs/mathis-sans-coupure/`.

## Phase 0 complète, pilotage assisté

PPO et SAC franchissent le seuil du contrat avec **98 poses sur 100 chacun**. Les réseaux
apprennent des corrections sur les trois commandes d'un pilote manuel. Le pilote seul obtient
97 poses et la meilleure précision. Les modèles évalués sont dans `models/`. Voir la
[fiche de phase 0](comparaisons/phase-0.md) pour les métriques, les résultats par graine et les
commandes pour évaluer ou rejouer PPO et SAC. Les premiers résultats et les commandes MuJoCo
pour les agents en commande directe figurent dans la [section Curriculum 3D](comparaisons/phase-0.md#curriculum-3d-sans-pilote).

Le **PPO autonome** a aussi validé la phase 0 avec **98 poses sur 100** au départ
complet. Le visualiseur charge ce modèle par défaut avec la touche `4`.

Pour comparer les **vols avec et sans pilote dans une seule fenêtre**, lance depuis la racine :

```powershell
$env:PYTHONPATH = (Resolve-Path players/hugo/src).Path
& .\players\hugo\run.ps1 demo_3d --mode compare --seed 10046
```

La comparaison démarre en pause. Les touches affichées en bas contrôlent le rejeu :

| Touche | Effet |
|---|---|
| `1` / `2` / `3` | Pilote seul / pilote + PPO / pilote + SAC. |
| `4` / `5` | PPO seul / SAC seul, à partir des modèles directs disponibles pour la phase. Le panneau propose aussi deux boutons. |
| `D` | Alterne entre les départs 10 046 et 7 200. Réinitialise les résultats et recadre la fusée et le pont. |
| `V` / `B` | Recule / avance parmi les versions d'entraînement des modèles assistés. |
| `P` / `N` / `R` | Lecture ou pause / un pas de simulation / rejouer le vol courant. |

La **graine de départ** fixe la position, la vitesse et l'orientation de la fusée au début du
vol. `--seed` permet de choisir d'autres départs. Le **nombre de décisions apprises** sélectionne
une version de PPO ou SAC. Il ne modifie pas le pilote seul ni l'état initial du vol.
Chaque choix de pilote repart en pause du même état. Appuie sur `P` pour lancer le vol.
Le tableau à droite conserve les résultats des vols terminés sur ce départ.
Le PPO autonome validé se trouve dans `models/phase0-ppo-direct.zip`. Pour SAC en
phase 0, le visualiseur peut charger l'essai local `runs/direct-full-sac/final.zip`.
Pour rejouer une autre sauvegarde autonome avec les touches `4` ou `5`, ajoute
`--direct-ppo chemin/vers/le-modele.zip` ou `--direct-sac chemin/vers/le-modele.zip`.

### Entraîner environ 100 000 décisions

Les 8 192 décisions du curseur correspondent aux sauvegardes assistées déjà produites.
L'entraîneur direct accepte un budget plus long. Une décision correspond à une commande
toutes les 50 ms de temps simulé. Les épisodes se succèdent pendant l'entraînement.

```powershell
$run = "players/hugo/runs/ppo-braking-$(Get-Date -Format yyyyMMdd-HHmmss)"
& .\players\hugo\run.ps1 train_direct --algo ppo --braking --steps 100352 --block 8192 --out $run
& .\players\hugo\run.ps1 train_direct --algo ppo --development --model "$run/best.zip"
```

`100352` est le multiple de 1 024 le plus proche de 100 000. `--block 8192` fixe
l'intervalle des évaluations et des sauvegardes pendant l'entraînement. `--development`
rejoue le modèle sur 20 départs complets de 80–120 m.

### Laisser l'entraînement tourner jusqu'à Ctrl+C

Depuis la racine du dépôt, lance le mode continu dans ton terminal PowerShell.
Cette commande reprend le PPO autonome au palier de 5–15 m. L'option `--high-starts`
ajoute 10 % de départs à 80–120 m avec un décalage réduit jusqu'au palier 6.
Tant que le palier courant est inférieur à 6, le mélange contient aussi 15 % de départs
du palier précédent. Les promotions demandent toujours 16 poses sur 20 au palier courant.
Avec `--promotion-streak 3`, il faut trois contrôles consécutifs à 16/20 ou plus
pour monter. Une série repart à zéro après un contrôle en dessous du seuil.

```powershell
$run = "players/hugo/runs/nuit-ppo-$(Get-Date -Format yyyyMMdd-HHmmss)"
& .\players\hugo\run.ps1 train_direct --algo ppo --braking --level 2 --high-starts --resume players/hugo/runs/braking-ppo-s0-suite/best.zip --continuous --block 16384 --out $run
```

Pour commencer à 80–120 m avec un décalage latéral réduit, remplace `--level 2` par
`--level 6`. À ce palier, 15 % des départs d'entraînement viennent du palier précédent.
L'évaluation `--development` garde les départs complets du contrat.

`--continuous` poursuit l'entraînement même après la sauvegarde d'un candidat pour
le contrat. Appuie sur **Ctrl+C** pour l'arrêter. `latest.zip` contient le dernier
bloc sauvegardé et `best.zip` le meilleur candidat de l'essai sur le curriculum.
Avec `--high-starts`, le départ complet est évalué après le premier bloc et ensuite
tous les seize blocs, ainsi qu'à la fin d'un essai à budget fixé.
`best-full.zip` conserve le meilleur candidat sur ce lot.

```powershell
& .\players\hugo\run.ps1 train_direct --algo ppo --braking --development --model "$run/best-full.zip"
```

#### Comparer les agents autonomes

**TRPO** est disponible dans le même paquet optionnel que TQC.
Utilise `train_direct --algo trpo` pour entraîner un réseau neuf. Pour
comparer les mises à jour en phase 1 depuis un pilote déjà appris,
`--init-from-ppo CHEMIN` copie les poids d'un PPO direct et initialise
un nouvel optimiseur. Le compte de décisions de TRPO démarre à zéro.
`--resume` reprend une sauvegarde TRPO existante.

TQC est disponible en option dans l'entraîneur direct et en rejeu MuJoCo.
Il utilise des critiques qui estiment une distribution du retour et
écartent ses valeurs les plus optimistes pour former leur cible.
Les commandes restent entièrement apprises.

Pour le comparer à SAC, installer la version correspondant au SB3 du
dépôt dans un dossier local, puis lancer les deux agents depuis des
réseaux neufs avec les mêmes départs et le même budget.

```powershell
uv pip install --no-deps --target players/hugo/runs/tqc-deps "sb3-contrib==2.9.2"
$env:PYTHONPATH = (Resolve-Path players/hugo/runs/tqc-deps).Path
$tqc = "players/hugo/runs/tqc-phase0-$(Get-Date -Format yyyyMMdd-HHmmss)"
& .\players\hugo\run.ps1 train_direct --algo tqc --phase 0 --seed 0 --braking --level 0 --high-starts --steps 65536 --block 8192 --full-check-interval 2 --out $tqc
```

Réutiliser `--phase 0 --official --model "$tqc/best-full.zip"` avec
`train_direct --algo tqc` pour évaluer une sauvegarde sur les 100 départs
officiels. Pour le témoin SAC, lancer les mêmes paramètres d'entraînement
dans un nouveau dossier en remplaçant `--algo tqc` par `--algo sac`.


Pour un essai SAC, `--sac-auto-alpha 0.03` apprend la température d'entropie à
partir de `0.03`. Le terminal et `history.json` donnent sa valeur après chaque
bloc. Pour reprendre une sauvegarde qui apprend déjà sa température, omets
l'option afin de garder la température et son optimiseur. Pour comparer avec
un SAC à température fixe, pars de la même sauvegarde à température fixe et
garde le budget, la graine et les réglages du curriculum identiques.

Pour reprendre SAC avec `--sac-policy-warmup`, le réseau chargé fournit les
actions des 4 096 premières décisions. Ces nouvelles transitions remplissent
la mémoire de rejeu avant que les mises à jour des réseaux reprennent.
Sans cette option, ces premières actions sont tirées uniformément au hasard.

Lors d'une reprise de SAC, `--sac-actor-lr` permet de ralentir les mises à
jour de la politique. L'option `--td3-actor-lr` applique le même principe à TD3.
Les deux conservent `--learning-rate` pour le critique.
Avec `--high-starts`, `--full-check-interval 2` mesure les départs complets
un bloc sur deux. `--min-full-score 12` arrête l'essai sous 12 poses sur ces
20 départs de développement. Le meilleur candidat reste dans `best-full.zip`.

Avec `--full-recoveries 3`, une reprise SAC ou TD3 conserve aussi le modèle
de départ comme candidat. Après deux contrôles consécutifs sous le seuil,
elle recharge son meilleur modèle et reprend avec une autre graine, dans
la limite de trois reprises. La mémoire de rejeu est reconstruite et les
décisions déjà consommées restent comptées dans le budget.

`--sac-reward-steps 8` utilise les récompenses de huit décisions successives
pour entraîner le critique de SAC. Avec un pas de 50 ms, il apprend ainsi
des conséquences immédiates sur 0,4 seconde avant de s'appuyer sur son
estimation de la suite. La commande de la fusée reste choisie à chaque pas.
`--td3-reward-steps 8` permet le même essai lors d'une reprise TD3.
`--td3-policy-warmup` collecte les 4 096 premières décisions avec le
réseau chargé et son bruit d'exploration avant de reprendre les mises à jour.
`--td3-exploration-noise` peut régler séparément l'amplitude de ce bruit.


`--settle-focus` ajoute un coût après le premier contact, selon la vitesse
de la fusée par rapport au pont, la vitesse de rotation et le nombre de pieds
encore en appui. Les sorties du réseau commandent toujours le moteur.

En phase 1, `--moving-deck-practice` réserve environ 40 % des épisodes
d'entraînement à un départ à 0,35–1,5 m au-dessus d'une barge déjà en
mouvement. `--moving-deck-practice-share 0.2` ramène cette part à 20 %.
Les autres épisodes suivent le curriculum sélectionné.
Les deux lots de mesure continuent à utiliser leurs départs habituels.

`--observe-deck-velocity` ajoute au PPO de phase 1 ou 2 les deux composantes
mesurées de la vitesse du pont dans le repère de la fusée. Lors d'une reprise,
leurs nouveaux poids commencent à zéro. L'évaluation et le rejeu déduisent
l'encodage depuis le modèle chargé. La surveillance PPO conserve cette option
lors du transfert en phase 2.

`--touchdown-focus` cible l'attente avant le premier contact lorsque la
fusée est basse et proche du pont. Une descente d'au moins 0,8 m/s
annule ce coût. Les conditions officielles d'atterrissage restent identiques.


L'option `--impact-focus` ajoute une pénalité de vitesse dans les 15 derniers
mètres au-dessus du pont, et pénalise davantage les impacts durs selon leur
vitesse. Elle agit uniquement sur la récompense du pilote autonome.

TD3 est disponible avec `train_direct --algo td3` en phase 0 (barge fixe) et en
phase 1 (barge mobile). Il commande seul la poussée et l'orientation du moteur.
Il ajoute un bruit gaussien à ses actions pendant l'entraînement et joue une
politique déterministe en évaluation. Voici un essai court en phase 0, suivi
d'un vol 3D à 80–120 m. Pour la phase 1, change `--phase 0` en `--phase 1` dans
les deux commandes, choisis un nouveau dossier et utilise la graine `7300`.

```powershell
$run = "players/hugo/runs/td3-p0-$(Get-Date -Format yyyyMMdd-HHmmss)"
& .\players\hugo\run.ps1 train_direct --algo td3 --phase 0 --seed 0 --braking --level 0 --high-starts --steps 16384 --block 8192 --out $run
& .\players\hugo\run.ps1 demo_3d --mode learned --phase 0 --algo td3 --control direct --direct-level 7 --seed 7200 --model "$run/final.zip"
```

Les versions intermédiaires sont des sauvegardes à **0, 2 048, 4 096 et 6 144 décisions**.
La version finale des deux modèles de phase 0 correspond à **8 192 décisions**. Même à zéro,
PPO et SAC ajoutent une correction issue d'un réseau initialisé à la commande du pilote manuel,
qui sait déjà atterrir dans beaucoup de cas. Un premier contact réussi ne prouve donc pas
que le réseau a appris quoi que ce soit.

Pour choisir une version et un départ depuis le terminal :

```powershell
& .\players\hugo\run.ps1 demo_3d --mode compare --seed 7200 --checkpoint 2048
```

Sur le départ 10 046, à 8 192 décisions, seul le pilote de référence échoue. Le départ 7 200
permet de comparer trois poses assistées ou manuelles. Ajoute `--headless` pour jouer les modes
disponibles dans le terminal.

Les sauvegardes intermédiaires restent dans `runs/`. Sur une autre copie du dépôt, on peut
recréer l'historique dans les dossiers attendus par le visualiseur :

```powershell
.\.venv\Scripts\python.exe -m rocket_hugo.train_phase0 --algo ppo --seed 2 --snapshot-every 2048 --out players/hugo/runs/phase0-history-ppo
.\.venv\Scripts\python.exe -m rocket_hugo.train_phase0 --algo sac --seed 1 --snapshot-every 2048 --out players/hugo/runs/phase0-history-sac
```

Les historiques de phase 1 se recréent de la même façon avec les graines des deux candidats :

```powershell
.\.venv\Scripts\python.exe -m rocket_hugo.train_landing --phase 1 --algo ppo --seed 2 --snapshot-every 2048 --out players/hugo/runs/phase1-history-ppo
.\.venv\Scripts\python.exe -m rocket_hugo.train_landing --phase 1 --algo sac --seed 1 --snapshot-every 2048 --out players/hugo/runs/phase1-history-sac
```

Le visualiseur indique les versions effectivement disponibles. Sans les dossiers d'historique,
il reste possible de comparer les deux modèles finaux dans `models/`.

Le mode `compare` démarre en **phase 0** par défaut. Ses modèles et ses versions restent
distincts de ceux de la phase 1. Tu peux spécifier `--phase 0` ou y revenir avec **F**.

## Rejouer le premier apprentissage PPO

Depuis la racine du dépôt, avec PyTorch et Stable-Baselines3 installés dans `.venv` :

```powershell
$env:PYTHONPATH = (Resolve-Path players/hugo/src).Path
.\.venv\Scripts\python.exe -m rocket_hugo.replay_vertical --run players/hugo/runs/vertical-ppo-s0 --seed 5100
```

La fenêtre s'ouvre en pause. Appuie sur `P` pour jouer un vol entier, ou sur `N` pour observer
chaque décision. `1` sélectionne le réseau avant entraînement, `2` à `5` les versions successives.
`R` rejoue la version courante. Tous les réseaux voient le même départ. Pour obtenir les issues
dans le terminal, ajoute `--headless`.

Sur cet exercice, l'agent part entre 1 et 6 m du pont et n'observe que la hauteur et la vitesse.
Il ne contrôle que la poussée. Une arrivée à moins de 0,2 m/s compte comme un contact doux.
La scène 3D affiche la trajectoire calculée par le modèle vertical analytique qui a servi à
l'entraînement. L'évaluation de la phase 0 complète utilisera le simulateur 3D et ses 100 graines.

Les versions et les résultats sont dans `players/hugo/runs/`, un dossier local ignoré par Git.
Pour reproduire un essai dans un nouveau dossier :

```powershell
.\.venv\Scripts\python.exe -m rocket_hugo.train_vertical --seed 0 --out players/hugo/runs/vertical-ppo-repro
```

Premier essai PPO sur CPU, trois graines d'entraînement, réseau de deux couches cachées de
32 unités et collecte par blocs de 512 décisions. Les nombres comptent les contacts **strictement
en dessous de 0,2 m/s** sur les mêmes 20 départs de développement.

| Décisions par modèle | Graine 0 | Graine 1 | Graine 2 |
|---:|---:|---:|---:|
| 0 | 0/20 | 0/20 | 0/20 |
| 8 192 | 0/20 | 0/20 | 0/20 |
| 16 384 | 0/20 | 0/20 | 0/20 |
| 24 576 | 20/20 | 20/20 | 20/20 |
| 32 768 | 20/20 | 0/20 | 20/20 |

Sur 20 autres départs (graines 6 100 à 6 119), les trois modèles finaux obtiennent respectivement
20/20, 0/20 et 20/20. Pour la graine 1, la vitesse moyenne finale vaut environ 0,2002 m/s, juste
au-dessus du seuil. Pour voir cette régression dans le visualiseur, ouvre `vertical-ppo-s1`
et compare les touches `4` et `5` sur le même départ. Les tests du contrat restent à part.

## Voir la scène 3D de Hugo

Depuis la racine, après `uv sync --all-packages --locked` :

```powershell
uv run --locked & .\players\hugo\run.ps1 demo_3d --mode brake
uv run --locked & .\players\hugo\run.ps1 demo_3d --mode freefall
uv run --locked & .\players\hugo\run.ps1 demo_3d --mode gimbal
```

La fenêtre suit la descente et affiche la hauteur, la vitesse verticale, l'inclinaison,
la poussée et la tuyère. Les panneaux techniques de MuJoCo sont masqués à l'ouverture.
Les raccourcis ci-dessous s'utilisent dans la fenêtre 3D, y compris après la fin du vol.

| Touche | Expérience | Option équivalente |
|---|---|---|
| `1` | Chute libre, moteur coupé. | `--mode freefall` |
| `2` | La poussée compense le poids. La fusée conserve sa vitesse de descente. | `--mode weight` |
| `3` | Freinage vertical avec une règle manuelle. | `--mode brake` |
| `4` | Départ incliné de 5°, freinage et tuyère centrée. | `--mode tilt-open` |
| `5` | Même départ, avec une correction de l'angle sur un axe. | `--mode tilt-stabilize` |
| `R` | Rejouer le scénario courant depuis son départ. | |
| `P` | Mettre en pause ou reprendre. | |
| `N` | Passer en pause et avancer d'une décision, soit 0,05 s de physique en vol. | |

`--mode gimbal` applique une tuyère fixe pour illustrer la rotation. `--mode random --seed 12`
joue des commandes aléatoires sur un départ du contrat. Ajoute `--headless` pour calculer
le résultat sans fenêtre. Ferme la fenêtre pour revenir au terminal.

Pour lancer **seulement la simulation et son visualiseur**, le moteur d'entraînement et CUDA ne sont pas
nécessaires. Cette commande utilise les versions de MuJoCo et Gymnasium du verrou sans installer tout le dépôt :

```powershell
Push-Location players/hugo/src
try {
    uv run --no-project --python 3.12 --with mujoco==4.0.1 --with gymnasium==1.4.0 & .\players\hugo\run.ps1 demo_3d --mode brake
} finally {
    Pop-Location
}
```

Pour inspecter la scène seule, ouvre [MuJoCo Studio dans le navigateur](https://live.mujoco.org/)
et dépose `players/hugo/src/rocket_hugo/assets/scene.xml`. La scène s'ouvre avec la gravité et les contacts.
Le programme Python `demo_3d` est nécessaire pour voir les scénarios de freinage et de tuyère.

## Première expérience : descente verticale

Depuis la racine du dépôt, après `uv sync --all-packages --locked` :

```powershell
uv run --locked python -m rocket_hugo.demo_vertical
uv run --locked pytest players/hugo
```

La démo compare trois commandes depuis le même départ : 100 m au-dessus du pont, à −10 m/s.
Le modèle vertical utilise uniquement la bibliothèque standard et peut aussi se lancer depuis la racine sans
installer la pile d'entraînement :

```powershell
Push-Location players/hugo/src
try { python -m rocket_hugo.demo_vertical } finally { Pop-Location }
```

| Commande | Effet sur la vitesse |
|---|---|
| `−1` | Moteur coupé. La gravité accélère la descente. |
| `0` | Poussée de 9 810 N. La vitesse reste à −10 m/s car la poussée compense exactement le poids. |
| Freinage | Une règle ajuste la poussée pour suivre une consigne de descente qui ralentit près du pont. |

À chaque décision, la règle lit la hauteur et la vitesse, puis choisit une commande entre −1 et +1.
Le modèle calcule l'accélération `poussée / masse − g`, puis la nouvelle hauteur et la nouvelle vitesse.
La commande dure 0,05 s. Si le pont est atteint entre deux décisions, le modèle s'arrête au premier contact
et affiche la vitesse juste avant l'impact.

Ce modèle sert de référence pour vérifier les unités et les trajectoires. L'altitude et la vitesse verticale
suffisent pour cette expérience. La phase 0 du contrat nécessite aussi les mouvements latéraux, l'attitude,
les quatre contacts et les règles complètes de fin d'épisode. Elle reste à implémenter et à valider.

## Où lire le code

| Emplacement | Rôle |
|---|---|
| `src/rocket_hugo/vertical.py` | État vertical, conversion de la commande en newtons, transition et premier contact. |
| `src/rocket_hugo/demo_vertical.py` | Départ fixe, trois scénarios et affichage. Le pilote de démo vit ici. |
| `src/rocket_hugo/assets/scene.xml` | Modèle MuJoCo de Hugo : fusée libre, mer, barge fixe, quatre jambes et points de mesure. |
| `src/rocket_hugo/env.py` | Départs, poussée et tuyère, observations, contacts, issues et récompenses de phase 0. |
| `src/rocket_hugo/demo_3d.py` | Rejoue des commandes prédéfinies dans le même environnement Gymnasium que le futur agent. |
| `tests/test_vertical.py` | Vérifications du mouvement et du calcul du contact. |
| `tests/test_env.py` | Vérifie Gymnasium, les commandes, la reproductibilité, le contact et la troncature. |
| `tests/test_setup.py` | Vérifie les imports du projet et la chute libre dans MuJoCo. |
| `pyproject.toml` | Déclare le paquet `rocket_hugo` et ses dépendances dans l'espace de travail `uv`. |
| `models/` | Accueillera les modèles finaux des phases validées. |

`reset()` tire un départ du contrat par défaut. Le départ vertical centré de la démo est une option de
diagnostic. `step(action)` renvoie l'observation suivante, la récompense et l'issue de l'épisode.
La performance d'un agent sur les 100 départs du contrat reste à mesurer.
