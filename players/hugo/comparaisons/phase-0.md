# Phase 0 — PPO et SAC sur barge fixe

## Protocole

Les deux algorithmes volent dans le même simulateur 3D sur les départs complets. Dans cette
expérience, ils utilisent le même **pilote de référence** et apprennent une **correction** sur les
trois commandes. Les corrections maximales sont 0,12 sur la poussée et 0,22 sur chaque commande
normalisée de tuyère, avant saturation. Le pilote seul sert de référence. Les expériences
en mode `direct`, où le réseau choisit toute la commande, sont décrites plus bas.

La récompense est commune : score de fin du simulateur, petit coût par décision et pour l'écart
latéral, et bonus pour une pose précise et lente. Les mesures du contrat sont calculées sur les
issues physiques et les contacts. Elles restent comparables aux mesures du pilote seul.

| Paramètre | PPO | SAC |
|---|---|---|
| Collecte | Blocs de 512 décisions, puis cinq passes de mise à jour | Mémoire de transitions ; début des mises à jour à 1 024 décisions |
| Fréquence des mises à jour | Une série de mises à jour après chaque bloc | Une mise à jour toutes les quatre décisions une fois la mémoire initialisée |
| Réseau, lot, taux d'apprentissage, actualisation | Deux couches de 32, lot 128, 0,0003, 0,995 | Mêmes valeurs ; SAC emploie ses propres réseaux de valeur et sa régulation de l'exploration |
| Budget et graines | 8 192 décisions par graine, graines 0, 1 et 2 | Identiques |

Les modèles sont comparés sur les graines de développement 7 200 à 7 219. Le choix se fait par
nombre de poses, puis distance médiane au centre, puis ordre des graines en cas d'égalité exacte.
On recharge seulement le candidat choisi de chaque algorithme pour l'évaluation officielle
(100 graines de 10 000 à 10 099, prédiction déterministe). Les graines officielles sont exclues de
l'entraînement et du choix des candidats.

## Développement

Chaque cellule montre le nombre de poses sur 20 et la distance médiane au centre.

| Graine d'entraînement | PPO | SAC |
|---:|---:|---:|
| 0 | 20/20 · 0,275 m | 20/20 · 0,396 m |
| 1 | 20/20 · 0,519 m | **20/20 · 0,356 m** |
| 2 | **20/20 · 0,188 m** | 20/20 · 0,583 m |

Les candidats retenus sont PPO graine 2 et SAC graine 1. Le pilote seul obtient 20/20 et une
distance médiane de 0,168 m sur le même lot. Les 20 poses suffisent à constater que chaque
réseau fonctionne avec le pilote sur ces départs, mais elles rendent la précision nécessaire
pour les départager.

## Évaluation officielle

| Politique | Posées / 100 | Distance médiane sur les poses | Vitesse verticale moyenne au premier contact | Inclinaison moyenne au premier contact | Échecs |
|---|---:|---:|---:|---:|---|
| Pilote seul | 97 | 0,114 m | −1,350 m/s | 0,947° | 2 hors zone, 1 impact dur |
| Pilote + PPO, graine 2 | **98** | 0,273 m | −1,353 m/s | 0,954° | 1 hors zone, 1 impact dur |
| Pilote + SAC, graine 1 | **98** | 0,492 m | −1,269 m/s | 1,014° | 2 hors zone |

Les deux réseaux dépassent le seuil de 95 poses avec le pilote. Ils réussissent les **mêmes
98 départs**. Par rapport au pilote seul, les deux récupèrent le départ 10 046 et réussissent
tous les départs qu'il réussit. PPO est plus précis que SAC sur les poses. SAC touche un peu
plus lentement en moyenne, mais ses deux épisodes hors zone ne font pas partie de cette moyenne.
Le pilote seul reste le plus précis au centre. Ces écarts décrivent ce protocole et ces candidats.
Ils ne démontrent pas qu'un des deux algorithmes est généralement supérieur, ni qu'un réseau
commandant seul la fusée atteint le même résultat.

Les [données par départ](donnees-phase-0.json) permettent de refaire les comparaisons appariées.

## Validation du PPO autonome

Le 29 novembre 2026, le PPO en commande directe a atteint **98 poses sur 100**
sur les graines officielles 10 000 à 10 099, depuis les départs complets de 80–120 m.
Les deux échecs sont un impact dur et un vol au temps limite. La distance médiane
sur les poses est de **1,555 m** et la vitesse verticale moyenne au premier contact
de **−0,415 m/s**.

Ce modèle est celui de la graine d'entraînement 0 à **1 146 880 décisions cumulées**.
Il a été choisi après **20 poses sur 20 en développement**, avant l'évaluation
officielle. Les résultats plus bas à pleine hauteur de cette fiche décrivent des
essais antérieurs. Le modèle validé se trouve dans [models](../models/phase0-ppo-direct.zip).

```powershell
& .\players\hugo\run.ps1 train_direct --phase 0 --algo ppo --braking --official --model players/hugo/models/phase0-ppo-direct.zip
```

Le SAC autonome de la nuit du 29 novembre a atteint le dernier palier. Son meilleur
contrôle de développement a donné **15 poses sur 20 à 80–120 m**, à 3 186 688
décisions cumulées. La sauvegarde est dans `best-full.zip` du dossier de cet essai.
Les versions suivantes ont régressé jusqu'à 0 pose sur 20, avec des vols le plus
souvent interrompus par la limite de temps en altitude. La phase 0 SAC autonome
reste à valider.

Deux reprises de la sauvegarde SAC de 15/20, avec la même graine d'entraînement
et 16 384 décisions supplémentaires, ont donné **2/20** avec la récompense
existante et **9/20** avec `--finish-focus` sur les départs complets de
développement. Cette option pénalise la remontée et le retard en altitude avant
le contact, puis la poussée et le manque d'appui des pieds après le contact.
La sauvegarde de 15/20 reste la meilleure mesurée dans ces essais.

La reprise longue avec `--finish-focus` a ensuite culminé à **7/20** avant de
retomber à **0/20**. Une autre reprise de la sauvegarde à 15/20, avec la
récompense de départ et `--learning-rate 0.00001`, a donné **13/20** après
8 192 décisions et **12/20** après 16 384 décisions.

## Reproduire

Depuis la racine, la pile peut être installée avec `uv sync --all-packages --locked`. Pour utiliser
la `.venv` locale avec CPU et les sources de travail dans PowerShell :

```powershell
$env:PYTHONPATH = (Resolve-Path players/hugo/src).Path
foreach ($algorithm in 'ppo', 'sac') {
    foreach ($trainingSeed in 0, 1, 2) {
        .\.venv\Scripts\python.exe -m rocket_hugo.train_phase0 --algo $algorithm --seed $trainingSeed --out "players/hugo/runs/repro-phase0-$algorithm-s$trainingSeed"
    }
}
```

Chaque dossier contient `model.zip` et `development.json`, dont les résultats détaillés par
épisode. `--wandb` active un journal local hors ligne, avec `group=hugo` et les tags `phase0` et
algorithme. Les essais peuvent être comparés à plus grande échelle à partir de ces fichiers.

Pour appliquer la règle de sélection à de nouveaux essais, passer leurs dossiers avec
`--candidates`. Pour évaluer les modèles conservés et comparer les trois pilotes dans la même fenêtre 3D :

```powershell
.\.venv\Scripts\python.exe -m rocket_hugo.evaluate_phase0 --algo ppo --model players/hugo/models/phase0-ppo-residual.zip --split official
.\.venv\Scripts\python.exe -m rocket_hugo.evaluate_phase0 --algo sac --model players/hugo/models/phase0-sac-residual.zip --split official
& .\players\hugo\run.ps1 demo_3d --mode compare --seed 10046
```

Dans la fenêtre, `P` reprend le vol. `1` choisit le pilote seul, `2` le pilote + PPO et
`3` le pilote + SAC. Avec les sauvegardes directes locales, `4` et `5` rejouent PPO et SAC
sans pilote sur le même départ. Le panneau à la souris propose aussi ces deux choix.
`D` change le départ et `V` / `B` permettent de comparer des versions d'entraînement
enregistrées. Le tableau conserve l'issue, la distance finale et la vitesse au premier contact
sur les vols terminés avec le départ et la version sélectionnés. Voir le
[README Hugo](../README.md) pour recréer les sauvegardes intermédiaires.

Les rapports locaux font foi pour cette série. WandB n'a pas produit de journal exploitable :
Windows a bloqué le lancement de son service, même en mode hors ligne.

## Premier essai de commande directe

En mode `direct`, la sortie de PPO ou de SAC commande toute la poussée et les deux axes
de tuyère. Le pilote manuel n'intervient à aucune décision. Nous avons lancé deux graines
par algorithme, 0 et 1, avec 8 192 décisions par graine et la même récompense que précédemment.

| Départs pendant l'entraînement | PPO, graines 0 / 1 | SAC, graines 0 / 1 |
|---|---|---|
| Complets, mesurés sur 20 autres départs complets | 0/20 · 0/20 | 0/20 · 0/20 |
| Près du pont, mesurés sur 20 autres départs proches | 0/20 · 0/20 | 9/20 · 0/20 |
| Près du pont, transfert sur 20 départs complets | 0/20 · 0/20 | 0/20 · 0/20 |

Le départ proche place la fusée à **4–10 cm** du pont, avec un décalage maximal de 35 cm et
une inclinaison maximale de 0,75°. Moteur coupé et tuyère centrée, une commande constante
réussit **20/20** sur ce lot. Ce test sert à détecter des difficultés d'exploration et de
stabilisation. Il n'établit pas que les réseaux ont appris une approche utile. Sur les départs
complets, les premiers réseaux sortent de zone ou tombent à l'eau. La suite consiste à
faire évoluer progressivement la hauteur et le désalignement pendant l'entraînement.

Les graines **7 500 à 7 519** mesurent le départ proche, **7 200 à 7 219** les départs complets
de développement. Le test officiel est réservé à un candidat qui réussit en développement.

```powershell
foreach ($algorithm in 'ppo', 'sac') {
    foreach ($trainingSeed in 0, 1) {
        .\.venv\Scripts\python.exe -m rocket_hugo.train_landing --phase 0 --control direct --algo $algorithm --seed $trainingSeed --out "players/hugo/runs/direct-$algorithm-s$trainingSeed"
        .\.venv\Scripts\python.exe -m rocket_hugo.train_landing --phase 0 --control direct --starts near-deck --algo $algorithm --seed $trainingSeed --out "players/hugo/runs/near-$algorithm-s$trainingSeed"
    }
}
```

## Curriculum 3D sans pilote

`rocket_hugo.train_direct` utilise un seul réseau à la fois pour les trois commandes. Il
applique directement la poussée et deux angles de tuyère, bornés à ±3° dans cette expérience.
L'agent observe les vitesses et les écarts dans le repère de la fusée. Les vitesses cibles
n'interviennent que dans la récompense. Les variantes de récompense valorisent le premier
contact doux et pénalisent la poussée après contact ou une vitesse de descente difficile à freiner.

Les huit paliers vont de 8–25 cm au départ complet du contrat (80–120 m). Une évaluation sur
les graines 7 600 à 7 619 déclenche la promotion à partir de 16 poses sur 20. La même scène
et les mêmes critères d'issue servent à tous les paliers. Le dernier palier conserve exactement
les départs du contrat. Les 100 départs officiels restent à part.

- [`direct_curriculum.py`](../src/rocket_hugo/direct_curriculum.py) tire les départs,
  encode les observations, applique les trois sorties du réseau et calcule la récompense.
- [`train_direct.py`](../src/rocket_hugo/train_direct.py) instancie PPO ou SAC de
  Stable-Baselines3, entraîne le réseau et enregistre les résultats à chaque évaluation.
- [`demo_3d.py`](../src/rocket_hugo/demo_3d.py) rejoue une sauvegarde dans MuJoCo.

```powershell
& .\players\hugo\run.ps1 train_direct --algo ppo --seed 0 --contact-focus --block 8192 --out players/hugo/runs/ppo-direct-curriculum
& .\players\hugo\run.ps1 train_direct --algo sac --seed 0 --out players/hugo/runs/sac-direct-curriculum
```

Chaque essai écrit `history.json`, `best.zip` et `final.zip` dans `runs/`. `--resume` reprend
les réseaux et leur optimiseur. Pour SAC, la mémoire de transitions se reconstitue avant
la prochaine mise à jour.

| Départs évalués | Meilleur PPO direct | Meilleur SAC direct |
| --- | ---: | ---: |
| Palier 1, 0,25–1,2 m | 20/20 | 20/20 |
| Palier 2, 1–4 m | 18/20 | 18/20 |
| Intermédiaire du palier 3, 2–8 m | 8/20 | 14/20 |
| Palier 3, 3–12 m | 7/20 | 4/20 |
| Phase 0 complète, 80–120 m, lot de développement | 0/20 | 0/20 |

Les quatre premières lignes donnent les maxima observés pendant les essais, parfois à des
sauvegardes différentes. Les derniers essais atteignent 8/20 en PPO et 10/20 en SAC au départ
intermédiaire avec la pénalité de freinage. À cette hauteur, les impacts trop durs sont
fréquents. Les sauvegardes rejouées à 80–120 m sortent de zone ou tombent à l'eau.

Pour reproduire l'essai qui expose les réseaux dès le départ aux hauteurs de la phase 0
complète, avec 15 % de départs tirés du palier précédent pendant l'entraînement. Sur cet
essai, après 65 536 décisions par algorithme, les deux réseaux sont restés à 0 pose sur
20 aux quatre évaluations de contrôle.

```powershell
foreach ($algorithm in 'ppo', 'sac') {
    & .\players\hugo\run.ps1 train_direct --algo $algorithm --seed 2 --level 7 --steps 65536 --contact-focus --brake-focus --out "players/hugo/runs/direct-full-$algorithm"
}
```

La phase 0 sans pilote reste à valider pour les deux algorithmes. Il faut d'abord atteindre
19/20 avec `--model ... --development`, puis 95/100 avec `--model ... --official` sur les
graines 10 000 à 10 099. Les essais ci-dessus n'ont pas utilisé ces 100 graines.

Le rejeu direct utilise le même encodage et la même échelle des commandes que l'entraînement.
Voici deux poses rejouées à partir des sauvegardes locales sur la graine 7 600.

```powershell
& .\players\hugo\run.ps1 demo_3d --mode learned --algo ppo --control direct --direct-level 2 --model players/hugo/runs/direct-curriculum-ppo-s1/final.zip --seed 7600
& .\players\hugo\run.ps1 demo_3d --mode learned --algo sac --control direct --direct-level 3 --direct-bridge --model players/hugo/runs/direct-bridge-sac/best.zip --seed 7600
```

### Apprendre à garder l'axe de la fusée près de la verticale

Sur les 20 départs complets de développement, les anciens modèles ont dépassé 60° d'inclinaison
sur 5 vols avec PPO et sur 20 avec SAC. L'angle est mesuré entre l'axe base–nez de la fusée
et la verticale. Le seuil contractuel de 60° est une fin d'épisode. Le dépassement de ce seuil
est visible dans MuJoCo sous « Hors zone : inclinaison > 60 deg ».

L'option `--attitude-focus` ajoute un coût croissant sur l'angle et la vitesse de rotation.
Le coût augmente plus vite après 12°, ce qui laisse une marge pour incliner la poussée
et se recentrer. La récompense valorise aussi une descente maîtrisée. Le réseau continue
de décider seul de la poussée et des deux angles de tuyère.

| Sauvegarde | Pic d'inclinaison médian | Sorties par basculement | Poses |
| --- | ---: | ---: | ---: |
| Ancien PPO direct | 53,6° | 5/20 | 0/20 |
| Ancien SAC direct | 60,1° | 20/20 | 0/20 |
| PPO, récompense d'attitude, graine 0, 16 384 décisions | 33,5° | 0/20 | 0/20 |
| PPO, récompense d'attitude, graine 1, 16 384 décisions | 32,4° | 0/20 | 0/20 |

Ce tableau utilise les graines de développement 7 200 à 7 219. Sur les graines 7 600 à
7 619, les essais PPO à budget et graines d'entraînement identiques ont donné 0 et 1
sorties par basculement avec la variante, contre 1 et 2 avec la seule pénalité de freinage,
après 16 384 décisions. À 81 920 décisions, les deux variantes avec récompense d'attitude
ont remonté à 8 et 9 sorties par basculement sur ce lot. Les deux premières sauvegardes
sélectionnées pour le tableau sont donc à conserver pour visualiser la stabilisation.

```powershell
$run = "players/hugo/runs/direct-attitude-ppo-$(Get-Date -Format yyyyMMdd-HHmmss)"
& .\players\hugo\run.ps1 train_direct --algo ppo --seed 0 --level 7 --steps 81920 --attitude-focus --brake-focus --out $run
& .\players\hugo\run.ps1 demo_3d --mode compare --seed 10046 --direct-ppo "$run/best.zip"
```

### Recentrage à hauteur complète

Avec `--approach`, les paliers gardent tous les 80–120 m d'altitude. Le rayon du disque
de départ passe de 2 à 7, puis 15 et enfin 30 m. L'inclinaison et la vitesse latérale
initiales augmentent aussi. Le dernier palier reprend exactement le départ du contrat.
La récompense utilise la réduction de la distance latérale et les écarts aux vitesses
visées. Près du pont, elle pénalise plus fortement une descente décentrée et donne un
meilleur score à un contact lent sur le pont qu'à une descente dans l'eau. La poussée et la
tuyère restent commandées par le réseau. Une décision dure toujours 50 ms dans MuJoCo.

Le terminal affiche le compteur de décisions, les poses, les contacts avec le pont et
la distance finale médiane de tous les vols. Le fichier `latest.zip` contient le réseau
du dernier bloc terminé. `best.zip` conserve la sauvegarde choisie sur les vols de
contrôle. `final.zip` contient les poids à la fin de l'essai. Chaque fichier enregistre
une politique que le simulateur peut rejouer.

Le palier centré reste ouvert. Sur 20 départs de contrôle, les deux premiers essais PPO
ont atteint au mieux une distance finale médiane de 35,0 et 24,1 m, avec 0 pose chacun.
Avec SAC, une sauvegarde intermédiaire a touché le pont deux fois, les deux contacts
étant trop rapides. Deux reprises PPO de 24 576 décisions avec la pénalité de proximité
et le bonus de contact n'ont produit aucun contact ni aucune pose sur ce même lot.
Le seuil de promotion de 16 poses n'a pas été atteint et les départs officiels n'ont pas
été utilisés par ces essais.

```powershell
& .\players\hugo\run.ps1 train_direct --algo ppo --approach --seed 1 --steps 24576 --block 8192 --resume players/hugo/runs/direct-approach-ppo-s1/best.zip --out players/hugo/runs/direct-approach-example
& .\players\hugo\run.ps1 demo_3d --mode compare --seed 7200 --approach-level 0 --direct-ppo players/hugo/runs/direct-approach-example/latest.zip
```

Lance le visualiseur dans un second terminal après le premier bloc. Dans MuJoCo,
`4` sélectionne PPO et `P` lance le vol. `R` redémarre le même départ et recharge
la sauvegarde si un nouveau bloc a été publié. Omettre `--approach-level 0` revient
au départ complet du contrat. Sur Windows, `run.ps1` utilise l'interpréteur Python 3.12
d'origine avec les dépendances de la `.venv`.

### Freinage avec augmentation progressive de la hauteur

`--braking` commence entre 1 et 4 m du pont, puis augmente la hauteur et le décalage
initial. Les deux reprises PPO ont atteint 19 poses sur 20 à 1–4 m, et la reprise SAC
20 sur 20. À 2–8 m, les deux PPO ont atteint respectivement 18 et 16 poses sur 20,
et SAC 18 sur 20. À 5–15 m, PPO a atteint 15 sur 20 et SAC 18 sur 20. Une reprise SAC
a atteint 6 sur 20 à 12–32 m. Les 20 départs de contrôle sont les graines 7 600 à 7 619.
Ces résultats mesurent des paliers d'entraînement, avec un décalage initial réduit.
Sur les graines de développement 7 200 à 7 219, les meilleures sauvegardes des deux reprises
ont donné 12 poses sur 20 pour PPO à 5–15 m et 4 sur 20 pour SAC à 12–32 m.
Toutes deux ont obtenu 0 sur 20 au départ complet à 80–120 m.

```powershell
& .\players\hugo\run.ps1 demo_3d --mode compare --seed 7208 --braking-level 3 --direct-ppo players/hugo/runs/braking-ppo-s0-suite/best.zip --direct-sac players/hugo/runs/braking-sac-s1-suite/best.zip
```

Dans cette fenêtre, `4` sélectionne PPO et `5` sélectionne SAC. Appuie sur `P` après
chaque sélection. Les deux modèles se posent sur le même départ de 12–32 m.
Le départ complet se rejoue avec la même commande sans `--braking-level 3`.

Pour recréer la sauvegarde dans un autre dossier, ajoute un horodatage au chemin de sortie.
La reprise charge le réseau autonome appris précédemment au palier de 1–4 m.

```powershell
$run = "players/hugo/runs/braking-demo-ppo-$(Get-Date -Format yyyyMMdd-HHmmss)"
& .\players\hugo\run.ps1 train_direct --algo ppo --braking --seed 0 --steps 8192 --block 8192 --resume players/hugo/runs/direct-curriculum-ppo-s1/final.zip --out $run
```

### Réglages de référence de Mathis

Le [journal de Mathis](https://github.com/Hugo-Rodrigues-Dev/rocket-landing-rl/blob/mathis/env-phase0/players/mathis/README.md)
attribue les 100 % en phase 0 et en phase 1 à son contrôleur PD. Ses essais autonomes PPO
et SAC ont été mesurés sur le départ facile. Le PPO v4 a atteint 74 % avant de retomber
à 0 % au premier changement de difficulté. SAC s'est posé sur 20 à 25 % des essais faciles.

`--reference` reprend son départ initial à 2–6 m, les poids de la récompense par
potentiel et, pour un réseau neuf, les couches 256/256, le lot de 256 et le taux
d'apprentissage de 0,0003. L'entraînement Hugo utilise un seul simulateur. Le potentiel
mesure la position, la vitesse, l'inclinaison, la rotation et les pieds sur le pont. Il
conserve sa valeur en fin d'épisode. Hugo ajoute un coût de −0,1 par décision et un échec
de −100 au temps écoulé. Le curriculum progresse par incréments de 0,05 et conserve
15 % de départs du palier précédent. Les commandes restent entièrement apprises, y
compris la poussée après contact.

Pour reprendre un réseau déjà appris, le taux est ramené à 0,0001 et l'architecture
du fichier est conservée. Le test du contrat reste réservé aux départs complets. Les
sauvegardes d'essai de cette section sont celles de la phase 0. La phase 1 a ses
propres modèles assistés et le tableau affiche l'indisponibilité des modèles autonomes.

Sur le lot de développement, le PPO repris a atteint 13 poses sur 20 à 9,8–17,4 m
et le SAC repris 12 sur 20 à 2–6 m. Au départ complet de 80–120 m, ces deux
sauvegardes ont obtenu 0 sur 20. La relance avec un critique SAC réinitialisé a aussi
obtenu 0 pose aux trois contrôles du premier palier.
Les essais avec un réseau neuf sont restés à 0 sur 20 au premier palier, jusqu'à
32 768 décisions pour PPO et 16 384 décisions évaluées pour l'essai SAC interrompu.
