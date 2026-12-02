# Expériences et reproduction

- [Bilan d’équipe](#bilan-equipe) — résultats par phase, écarts de protocole et limites.
- [Phase 0](#phase-0) et [phase 1](#phase-1) — comparaisons PPO/SAC, réglages, métriques et reproduction.
- [Journal des agents autonomes](#journal) — essais intermédiaires, échecs et relances PPO, SAC, TD3, TQC et TRPO.
- [Commandes et campagnes complémentaires](#commandes-et-campagnes-complémentaires) — démos, télémétrie et commandes historiques.

<a id="bilan-equipe"></a>

## Bilan d’équipe

Projet IA & RL · Hugo Rodrigues, Mathis Lambert et Quentin Bouchot · 2 décembre 2026

**Objectif.** Entraîner un agent à poser une fusée sur quatre pieds dans un simulateur 3D Gymnasium/MuJoCo. La difficulté augmente avec le déplacement de la barge, le carburant limité, les vagues et le vent. [Contrat](../../../CONTRACT.md)

### Résultats par phase

Poses sur 100 départs d’évaluation par phase, en mode déterministe (graines 10 000 à 10 099).

| Phase                 | Seuil | Hugo · commande directe           | Mathis · PPO grouped                                             | Quentin · relais PPO à 2 m |
| --------------------- | ----: | ---------------------------------- | ----------------------------------------------------------------- | ---------------------------- |
| 0 · Barge fixe       |    95 | **98 PPO**, **95 SAC** | **100**                                                     | **100**                |
| 1 · Barge mobile     |    90 | 87 PPO, 78 TRPO                    | **99** avec le modèle de phase 0                           | **100**                |
| 2 · Carburant et RCS |    85 | 63 PPO, scène historique à 80 kg | **98** avec pieds amortis | **100** avec pieds amortis |
| 3 · Vagues           |    80 | 13 et 13 PPO, pieds rigides | **91**, même PPO de phase 2 | **98** avec pieds amortis |
| 4 · Vent             |    75 | 15 et 16 PPO, pieds rigides | — | **97** avec pieds amortis |

#### Ce que les scores permettent de comparer

Hugo a intégré le réservoir de 50 kg, le RCS dès la phase 2 et les pieds amortis de Mathis. Le tableau conserve les scores Hugo des campagnes précédentes. Les nouveaux scores restent à mesurer après reprise du PPO. Chez Quentin, le relais associe deux PPO avec passage au spécialiste à 2 m. [Mathis](https://github.com/Hugo-Rodrigues-Dev/rocket-landing-rl/blob/bfffb97/players/mathis/README.md) · [Quentin](../../quentin/README.md#contrat-v2-avec-pieds-amortis)

### Progression des algorithmes

| Équipe · étape                   | Réglage déterminant                                                                                                                   | Résultat et enseignement                                                                                                                                                                         |
| ----------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Hugo · PPO vertical                | Réseau 32–32, collecte 512, γ = 0,995                                                                                                | 20/20 pour 3 graines à 24 576 décisions. Une graine retombe à 0/20 au dernier checkpoint, juste au-dessus du seuil d’impact.                                                                  |
| Hugo · PPO et SAC résiduels       | Même pilote et réseau 32–32, 8 192 décisions par graine                                                                             | Les deux passent de 97 à 98 poses en phase 0 en récupérant le même départ. Sur les 97 poses communes, SAC touche plus doucement (−0,082 m/s en médiane) et plus loin du centre (+32,5 cm). |
| Hugo · PPO et SAC autonomes        | Curriculum en altitude. PPO avec blocs de 1 024. En reprise SAC, taux acteur 3 × 10⁻⁷, critique 3 × 10⁻⁵, retour sur 8 décisions | En phase 0, PPO atteint 98/100 à 1,15 M de décisions et SAC 95/100 à 8,45 M.                                                                                                                   |
| Hugo · Barge mobile                | PPO au taux de 3 × 10⁻⁵, 20 % de départs proches du pont et récompense de stabilisation                                            | Le meilleur contrôle donne 87/100. Parmi les 13 échecs, 7 atteignent le délai et 5 sortent de zone. Le relais terminal reste à évaluer.                                                      |
| Hugo · Vagues et vent             | Transfert PPO, 16 384 décisions par graine et par phase, taux de 3 × 10⁻⁵, γ = 0,999, départs complets                              | 13 et 13 poses en phase 3, 15 et 16 en phase 4. Sur les quatre évaluations, 215 des 244 impacts durs surviennent avec le réservoir vide. Le freinage sous contrainte de carburant est prioritaire. |
| Mathis · Récompense et curriculum | Passage de 20 à 10 Hz, γ de 0,995 à 0,998, puis cône d’approche et repère de cap                                                  | Les premiers agents planent ou ratent le pont. Le PPO passe de 1 à 100 poses après les changements de guidage et de curriculum.                                                                 |
| Mathis · MLP et grouped            | MLP 256–256 contre trois encodeurs de 64 unités, même PPO, 1,5 M de décisions                                                       | Les deux font 100/100 en phase 0. Le réseau groupé atteint les départs complets plus tôt (316 k contre 881 k) et se pose plus près du centre (0,22 contre 0,64 m), sur une seule graine.     |
| Mathis · Carburant                 | PPO grouped, 50 kg, coût de 0 / 0,5 / 1 / 2 par kg                                                                                     | 81 / 86 / 96 / 82 poses. Au coût de 1/kg, quatre nouveaux entraînements donnent 93, 83, 88 et 73 poses. La performance dépend de la graine.                                                    |
| Mathis · Vagues                    | Transfert du PPO de phase 2, houle réduite à ±2,1° et pieds amortis | À houle identique, la suspension fait passer le même PPO de 81 à 91 poses en phase 3. |
| Quentin · Imitation puis RL direct | DAgger, puis PPO et SAC sur le même curriculum (750 k décisions, 3 graines)                                                           | DAgger atteint 96/100 en phase 0. En RL direct, PPO apprend plus vite au palier 0,20, tandis que les départs complets restent difficiles.                                                        |
| Quentin · Résiduel puis relais    | Résiduel à 8 192 puis 32 768 décisions. Spécialiste entraîné sur états à 0,8 et 2 m, puis ajout du RCS | Sur le protocole historique, le relais à 2 m passe de 87 à 90 poses en phase 4 grâce au RCS. Avec le contrat v2, il atteint 97 poses avec pieds amortis. |

[Essais et configurations de Hugo](#phase-0) · [Graphique apparié de phase 0](comparaison-appariee-phase-0.png) · [Campagnes de Mathis](https://github.com/Hugo-Rodrigues-Dev/rocket-landing-rl/blob/bfffb97/players/mathis/README.md) · [Expériences de Quentin](../../quentin/README.md)

### Sujet CPE et objectif « Excellent »

| Critère                    | Priorité avant le rendu                                                                                                                       |
| --------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------- |
| **Environnement**     | Livrer une démo et un rejeu reproductible selon le contrat v2. Montrer les tests des contacts, du carburant et des perturbations.             |
| **Réseau**           | Répéter MLP contre grouped avec les mêmes budgets et plusieurs graines. Rapporter précision, vitesse au contact et temps d’apprentissage. |
| **Algorithmes**       | Comparer PPO, SAC et TD3 en commande directe sur la même phase. Relier leurs modes d’exploration aux comportements observés.                |
| **Expérimentations** | Lancer un Sweep W&B sur le taux, γ et l’entropie de PPO. Sélectionner en développement, puis confirmer sur de nouvelles graines.           |
| **Analyse**           | Montrer les résultats par graine, les intervalles et les causes d’échec. Retenir deux conclusions étayées pour la soutenance.             |

<a id="phase-0"></a>

## Phase 0 — barge fixe

### Protocole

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

### Développement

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

### Évaluation officielle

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

### Validation du PPO autonome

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

### Reproduire

Depuis la racine, la pile peut être installée avec `uv sync --all-packages --locked`. Pour utiliser
la `.venv` locale avec CPU et les sources de travail dans PowerShell :

```powershell
$env:PYTHONPATH = (Resolve-Path players/hugo/src).Path
foreach ($algorithm in 'ppo', 'sac') {
    foreach ($trainingSeed in 0, 1, 2) {
        .\.venv\Scripts\python.exe -m rocket_hugo.training.train_landing --algo $algorithm --seed $trainingSeed --out "players/hugo/runs/repro-phase0-$algorithm-s$trainingSeed"
    }
}
```

Chaque dossier contient `model.zip` et `development.json`, dont les résultats détaillés par
épisode. `--wandb` active un journal local hors ligne, avec `group=hugo` et les tags `phase0` et
algorithme. Les essais peuvent être comparés à plus grande échelle à partir de ces fichiers.

Pour appliquer la règle de sélection à de nouveaux essais, passer leurs dossiers avec
`--candidates`. Pour évaluer les modèles conservés et comparer les trois pilotes dans la même fenêtre 3D :

```powershell
.\.venv\Scripts\python.exe -m rocket_hugo.training.evaluate_landing --algo ppo --model players/hugo/models/phase0-ppo-residual.zip --split official
.\.venv\Scripts\python.exe -m rocket_hugo.training.evaluate_landing --algo sac --model players/hugo/models/phase0-sac-residual.zip --split official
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

### Premier essai de commande directe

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
        .\.venv\Scripts\python.exe -m rocket_hugo.training.train_landing --phase 0 --control direct --algo $algorithm --seed $trainingSeed --out "players/hugo/runs/direct-$algorithm-s$trainingSeed"
        .\.venv\Scripts\python.exe -m rocket_hugo.training.train_landing --phase 0 --control direct --starts near-deck --algo $algorithm --seed $trainingSeed --out "players/hugo/runs/near-$algorithm-s$trainingSeed"
    }
}
```

### Curriculum 3D sans pilote

`rocket_hugo.training.train_direct` utilise un seul réseau à la fois pour les trois commandes. Il
applique directement la poussée et deux angles de tuyère, bornés à ±3° dans cette expérience.
L'agent observe les vitesses et les écarts dans le repère de la fusée. Les vitesses cibles
n'interviennent que dans la récompense. Les variantes de récompense valorisent le premier
contact doux et pénalisent la poussée après contact ou une vitesse de descente difficile à freiner.

Les huit paliers vont de 8–25 cm au départ complet du contrat (80–120 m). Une évaluation sur
les graines 7 600 à 7 619 déclenche la promotion à partir de 16 poses sur 20. La même scène
et les mêmes critères d'issue servent à tous les paliers. Le dernier palier conserve exactement
les départs du contrat. Les 100 départs officiels restent à part.

- [`direct_curriculum.py`](../src/rocket_hugo/training/direct_curriculum.py) tire les départs,
  encode les observations, applique les trois sorties du réseau et calcule la récompense.
- [`train_direct.py`](../src/rocket_hugo/training/train_direct.py) instancie PPO ou SAC de
  Stable-Baselines3, entraîne le réseau et enregistre les résultats à chaque évaluation.
- [`demo_3d.py`](../src/rocket_hugo/demos/demo_3d.py) rejoue une sauvegarde dans MuJoCo.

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

#### Apprendre à garder l'axe de la fusée près de la verticale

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

#### Recentrage à hauteur complète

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

#### Freinage avec augmentation progressive de la hauteur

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

#### Réglages de référence de Mathis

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

<a id="phase-1"></a>

## Phase 1 — barge mobile

### Ce qui change

- La géométrie du pont est fixée à un corps avec deux glissières horizontales. Sa vitesse est
  présente dans MuJoCo, y compris pendant la résolution du contact et du frottement.
- Une cible de vitesse est tirée toutes les 50 ms avec un processus d'Ornstein–Uhlenbeck
  (`θ = 0,5 s⁻¹`, `σ = 1 m/s/√s`). La cible est bornée à **3 m/s** et le pont la suit avec
  une accélération bornée à **0,5 m/s²**. La barge démarre immobile au centre.
- La position, la vitesse et les critères de contact sont relatifs au pont. Les observations
  passent de 19 à 21 valeurs, avec les deux composantes de vitesse de la barge. Les trois
  commandes de la fusée restent les mêmes. La cible future du pont ne fait pas partie des observations.

### Protocole

PPO et SAC apprennent chacun des corrections au même pilote de référence, comme en phase 0.
Le pilote utilise la position et la vitesse relatives au pont. Aucun gain du pilote n'a été
modifié pour cette première comparaison. Même récompense, même configuration d'algorithme
et **8 192 décisions** par graine d'entraînement (0, 1 et 2). Les graines **7 300 à 7 319**
servent au développement. On sélectionne le candidat par nombre de poses puis distance
médiane sur ce lot avant de lancer l'évaluation du contrat sur les graines **10 000 à 10 099**.

| Graine d'entraînement | PPO, poses / 20 | SAC, poses / 20 |
|---:|---:|---:|
| 0 | 15 | 14 |
| 1 | 14 | **16** |
| 2 | **17** | 15 |

Le pilote seul réussit 15 poses sur 20. Les sélections de PPO (graine 2) et SAC (graine 1)
sont évaluées sur le lot officiel, distinct de ce tableau.

### Évaluation officielle

| Politique | Posées / 100 | Distance médiane sur les poses | Vitesse verticale relative au premier contact | Inclinaison au premier contact | Échecs |
|---|---:|---:|---:|---:|---|
| Pilote seul | 71 | 0,762 m | −1,387 m/s | 2,338° | 14 temps écoulés, 15 hors zone |
| Pilote + PPO | 75 | 0,768 m | −1,140 m/s | 2,429° | 14 temps écoulés, 11 hors zone |
| Pilote + SAC | 74 | 0,963 m | −1,518 m/s | 2,299° | 14 temps écoulés, 12 hors zone |

Les trois politiques enregistrent un premier contact dans les 100 épisodes. Le problème observé
est donc la stabilisation après le contact. Par exemple, sur le départ de développement 7 300,
le pilote arrive près du centre et reste sur deux pieds au temps limite. Sur le départ officiel
10 011, le pilote atteint aussi le temps limite et les deux réseaux réussissent la pose.

Le seuil est de **90 poses sur 100**. La phase n'est pas encore validée. La prochaine expérience
consistera à travailler l'approche finale et le maintien de l'équilibre, sur les départs de
développement. Les rapports JSON locaux contiennent les issues détaillées par départ.

### Reprise du PPO autonome de phase 0

Le même réseau de 15 entrées peut être repris avec la barge mobile. Sa position et sa
vitesse lui sont données dans le repère du pont, comme en phase 0. Le réseau commande
directement la poussée et les deux angles de tuyère. Le transfert commence au palier 7
afin de travailler sur les départs complets de 80–120 m. Les évaluations de développement
de cette phase utilisent les graines 7 300 à 7 319.

Le PPO de phase 0, rejoué directement sur la barge mobile, a réussi **10 poses sur 20**
et touché le pont 20 fois sur le lot de développement. Le premier bloc d'adaptation
de 8 192 décisions a obtenu **8 poses sur 20** sur ce même lot. Ce contrôle court
vérifie le transfert et le rejeu de phase 1.

Au contrôle du 29 novembre au matin, le meilleur PPO de la reprise avait atteint
**17 poses sur 20** à 80–120 m au bout de 6 692 864 décisions cumulées. Il a touché
le pont sur tous les vols de cette évaluation. Deux vols ont atteint le temps
limite et un est sorti de zone. Le modèle phase 0 validé a servi de point de
départ et a gardé son fichier séparé.
Une reprise courte de 16 384 décisions avec `--finish-focus` a également
obtenu 17/20 en développement.

```powershell
$run = "players/hugo/runs/nuit-ppo-phase1-$(Get-Date -Format yyyyMMdd-HHmmss)"
& .\players\hugo\run.ps1 train_direct --phase 1 --algo ppo --braking --level 7 --high-starts --resume players/hugo/models/phase0-ppo-direct.zip --continuous --block 8192 --out $run
```

Après l'entraînement, utilise `--phase 1 --development --model "$run/best-full.zip"`
pour mesurer les départs complets.

Le meilleur PPO de la nuit a atteint **18/20 en développement** à 7 438 336 décisions.
Ce candidat a ensuite obtenu **73 poses sur 100** en évaluation officielle, sous le
seuil de 90/100. Il a touché le pont 100 fois. Les échecs comprennent 16 temps écoulés,
8 sorties de zone, 2 impacts durs et 1 chute à l'eau.
La reprise de ce candidat avec `--learning-rate 0.00003` a obtenu **16/20** après
8 192 décisions et **18/20** après 16 384 décisions, sur le lot de développement.

### Reproduire

```powershell
$env:PYTHONPATH = (Resolve-Path players/hugo/src).Path
foreach ($algorithm in 'ppo', 'sac') {
    foreach ($trainingSeed in 0, 1, 2) {
        & .\players\hugo\run.ps1 train_landing --phase 1 --algo $algorithm --seed $trainingSeed --out "players/hugo/runs/phase1-$algorithm-s$trainingSeed"
    }
    $candidates = @(0..2 | ForEach-Object { "players/hugo/runs/phase1-$algorithm-s$_" })
    & .\players\hugo\run.ps1 evaluate_landing --phase 1 --algo $algorithm --candidates @candidates --split official --out "players/hugo/runs/phase1-$algorithm-official.json"
}
& .\players\hugo\run.ps1 evaluate_landing --phase 1 --algo pilot --split official
& .\players\hugo\run.ps1 demo_3d --phase 1 --mode compare --seed 10011
```

Pour tester un budget plus long avec pilote, utilise un nouveau dossier d'essai.
Le script évalue le modèle sur les 20 départs de développement après l'entraînement.

```powershell
$run = "players/hugo/runs/phase1-ppo-$(Get-Date -Format yyyyMMdd-HHmmss)"
& .\players\hugo\run.ps1 train_landing --phase 1 --algo ppo --steps 100352 --out $run
```

Dans la fenêtre, **F** fait défiler les phases 0, 1 et 2.
Le mode comparaison peut charger les candidats locaux dont les rapports contiennent la
sélection de développement. Les essais et leurs fichiers intermédiaires restent dans `runs/`.

Pour voir l'apprentissage à budget croissant, utiliser le curseur du panneau de rejeu ou
`V` / `B`. Les crans correspondent à **0, 2 048, 4 096, 6 144 et 8 192 décisions**.
Le changement remet le vol en pause sur le même départ. Les commandes pour recréer les
historiques sont dans le [README de Hugo](../README.md).

Sur le départ de rejeu **10 011**, PPO atteint la limite de temps à 0 décision et réussit
à 2 048. SAC se pose à 0 et à 2 048 décisions, sort de la zone à 4 096, atteint la limite
à 6 144, puis se pose à 8 192. Le pilote de référence agit déjà à 0 décision : le réseau
initialisé ajoute une correction et peut réussir certains vols avant toute mise à jour.
Ces vols illustrent l'évolution sur un départ fixe. Les résultats officiels ci-dessus
mesurent la performance sur l'ensemble des 100 départs.

#### Essais autonomes

Le PPO repris avec un taux de 0,00003 atteint **18/20** au meilleur contrôle
de développement à 80–120 m. Le meilleur modèle de la reprise évalué sur le
lot officiel obtient **75/100**, avec 99 contacts et 12 fins par limite de temps.
Le seuil de la phase est de **90/100**.

TD3 autonome, graine 0, cumule **0 pose et 16 contacts sur 20 au palier 0**
après 16 384 décisions. Son premier contrôle à 80–120 m donne 0 pose sur 20.

<a id="journal"></a>

## Journal des agents autonomes

### Résultats conservés

Sur les 100 départs du contrat, PPO a donné **98/100 en phase 0**,
**75/100 au mieux en phase 1** et **63/100 en phase 2** sur un essai de transfert.
Le dernier checkpoint PPO retenu en phase 1 a donné **74/100**.
TRPO, initialisé depuis PPO, a donné **75/100 en phase 1**.
En phase 0, SAC a atteint **82/100**, TD3 **40/100** et TQC **0/100**.
Les seuils des phases 1 et 2 sont respectivement 90 et 85 poses.

Les sections suivantes conservent le détail des essais intermédiaires.
Les chemins sous `runs/` désignent les sauvegardes locales de ces essais.

### Historique des essais

Les contrôles de développement ci-dessous portent sur 20 départs complets à
80–120 m. La validation du contrat porte sur 100 autres départs et demande
95 poses en phase 0, puis 90 en phase 1.

| Agent | Dernière mesure | Décision |
| --- | --- | --- |
| PPO, phase 1 | **71/100 officiel**, avec 100 premiers contacts. Une sauvegarde précédente avait donné 75/100. | Laisser le suivi de phase 1 actif. Travailler la stabilisation après le premier contact. |
| SAC, phase 0 | **15 → 15 → 14 → 16 → 16/20**. Au palier 7, 14/20 sur les derniers blocs. Arrêt au budget de 65 536 décisions. | Continuer avec la graine 2, l'acteur lent et les retours sur huit décisions. |
| TD3, phase 0 | **7 → 6 → 4/20**, alors que le palier 6 restait à 13–14/20. Arrêt sous le seuil de 5. Record de développement de **9/20**. | Repartir de la sauvegarde à 9/20, garder le palier 6 et réduire le taux d'apprentissage. |

### PPO, test officiel de phase 1

Le candidat à 9 191 424 décisions a obtenu 19/20 en développement, puis 71/100
sur le lot officiel. Il a touché la barge pendant les 100 vols. Les 29 échecs
comprennent 14 fins par limite de temps, 13 sorties de zone avec une
inclinaison maximale supérieure ou égale à 60° et 2 chutes à l'eau.
Il y a eu zéro impact dur. La vitesse verticale moyenne au premier contact
était de −0,82 m/s et l'inclinaison moyenne de 1,73°. Les poses réussies se
trouvaient à une distance médiane de 2,73 m du centre du pont.

Le travail restant est de stabiliser l'engin après le premier contact. Les
derniers gains sur 20 départs donnent un signal de développement. Le transfert
en phase 2 reste conditionné au résultat officiel d'au moins 90/100.

Un essai séparé avec `--finish-focus --attitude-focus` a donné **19/20**
en développement après 8 192 décisions supplémentaires. Il reste au même
niveau que le meilleur contrôle de la relance en cours. La comparaison
sur le test officiel est encore à faire après une série de contrôles stables.

### Entraînements SAC et TD3 sans surveillance

Utiliser deux terminaux distincts depuis la racine du dépôt. Chaque essai
peut ajouter jusqu'à 1 048 576 décisions. Le temps réel dépend de la vitesse
du simulateur et des autres entraînements en cours.

Avec `--full-recoveries 3`, le modèle de départ est évalué et conservé comme
premier candidat. Après deux contrôles complets consécutifs sous le seuil,
l'entraînement recharge son meilleur modèle et reprend avec une autre
graine, au plus trois fois. La reprise conserve le budget déjà consommé
et reconstruit la mémoire de rejeu. Pour comparer les résultats, consulter
les lignes « départ complet » et la sauvegarde `best-full.zip`.

#### SAC

```powershell
$sac = "players/hugo/runs/sac-apres-midi-$(Get-Date -Format yyyyMMdd-HHmmss)"
& .\players\hugo\run.ps1 train_direct --algo sac --phase 0 --seed 2 --braking --level 7 --high-starts --learning-rate 0.00003 --sac-actor-lr 0.0000003 --sac-reward-steps 8 --resume players/hugo/runs/sac-retour8-suite-20261129-131248/best-full.zip --steps 1048576 --block 8192 --full-check-interval 2 --min-full-score 12 --full-recoveries 3 --out $sac
```

#### TD3

Le premier bloc avec le taux réduit donne **16/20 au palier 6** et
**7/20 sur les départs complets**, contre 9/20 pour sa sauvegarde de départ.
Ce résultat justifie un essai borné avec protection du meilleur modèle.

```powershell
$td3 = "players/hugo/runs/td3-apres-midi-$(Get-Date -Format yyyyMMdd-HHmmss)"
& .\players\hugo\run.ps1 train_direct --algo td3 --phase 0 --seed 0 --braking --level 6 --high-starts --finish-focus --promotion-streak 3 --learning-rate 0.00001 --resume players/hugo/runs/td3-phase0-20261129-104623/best-full.zip --steps 1048576 --block 8192 --full-check-interval 2 --min-full-score 5 --full-recoveries 3 --out $td3
```

### Relances après les derniers essais PPO et TRPO

Lance chaque bloc PowerShell dans son propre terminal, depuis la racine du
dépôt. Pour avancer vers la phase 2, lance **PPO** en premier. **SAC** peut
tourner en parallèle. Garde **TRPO** comme comparaison de phase 1 et
**TD3/TQC** comme essais secondaires à reprendre séparément. Les cinq
agents commandent la fusée seuls.

#### PPO · phase 1, priorité

La relance avec 20 % de départs près du pont a tenu 18–19/20 en développement,
puis obtenu 70/100 au test officiel. On repart du PPO à 74/100 avec la
vitesse instantanée de la barge comme nouvelle entrée. Les autres réglages
gardent l'exercice d'appui à 20 %.
L'essai court a donné 17 puis 19/20 à 80–120 m. Son score officiel reste à mesurer.

~~~powershell
$ppo = "players/hugo/runs/ppo-phase1-stabilisation-vitesse-$(Get-Date -Format yyyyMMdd-HHmmss)"
& .\players\hugo\run.ps1 train_direct --algo ppo --phase 1 --seed 0 --braking --level 7 --high-starts --observe-deck-velocity --moving-deck-practice --moving-deck-practice-share 0.2 --finish-focus --settle-focus --learning-rate 0.00003 --resume players/hugo/runs/ppo-phase1-stabilisation-20261129-152917/best-full.zip --steps 32768 --block 8192 --full-check-interval 1 --out $ppo
~~~

Relancer la surveillance en lui donnant le nouveau dossier. Le filtre
« ppo-phase1-stabilisation-* » retrouve ce nouvel essai. La phase 2
reste conditionnée à 90/100 sur le test officiel.

#### SAC · phase 0, en parallèle

Garder l'acteur lent et les retours sur huit décisions. Repartir du
modèle mesuré à 82/100 et changer la graine pour tester la stabilité de la
reprise. Les contrôles de développement et le test officiel gardent
leurs graines dédiées.

~~~powershell
$sac = "players/hugo/runs/sac-phase0-attitude-s3-$(Get-Date -Format yyyyMMdd-HHmmss)"
& .\players\hugo\run.ps1 train_direct --algo sac --phase 0 --seed 3 --braking --level 7 --high-starts --attitude-focus --learning-rate 0.00003 --sac-actor-lr 0.0000003 --sac-reward-steps 8 --resume players/hugo/runs/sac-phase0-attitude-20261129-151642/best-full.zip --steps 65536 --block 8192 --full-check-interval 1 --min-full-score 12 --full-recoveries 1 --out $sac
~~~

#### TRPO · phase 1, comparaison facultative

La dernière relance a fait 18/20 aux quatre contrôles complets et
72/100 au test officiel. Reprendre son précédent candidat à 73/100 et
réduire à 20 % la part des départs proches du pont, comme dans le test PPO.

~~~powershell
$env:PYTHONPATH = (Resolve-Path players/hugo/runs/tqc-deps).Path
$trpo = "players/hugo/runs/trpo-phase1-appuis20-$(Get-Date -Format yyyyMMdd-HHmmss)"
& .\players\hugo\run.ps1 train_direct --algo trpo --phase 1 --seed 0 --braking --level 7 --high-starts --moving-deck-practice --moving-deck-practice-share 0.2 --finish-focus --settle-focus --learning-rate 0.00001 --resume players/hugo/runs/essai-trpo-phase1-1795964511875/best-full.zip --steps 32768 --block 8192 --full-check-interval 1 --out $trpo
~~~

#### TD3 · phase 0, si tu reprends la comparaison

Repartir du modèle à 11/20, garder le départ intermédiaire du palier 7 et
l'acteur lent. Tester une autre graine sur un budget court, avec un seuil
de reprise sur le lot complet.

~~~powershell
$td3 = "players/hugo/runs/td3-phase0-transition-s3-$(Get-Date -Format yyyyMMdd-HHmmss)"
& .\players\hugo\run.ps1 train_direct --algo td3 --phase 0 --seed 3 --braking --level 7 --bridge --high-starts --promotion-streak 3 --finish-focus --learning-rate 0.00001 --td3-actor-lr 0.000001 --resume players/hugo/runs/td3-transition-acteur-lent-20261129-143123/best-full.zip --steps 32768 --block 8192 --full-check-interval 1 --min-full-score 7 --full-recoveries 1 --out $td3
~~~

#### TQC · phase 0, si tu reprends la comparaison

Repartir du modèle à 19/20 sur les départs courts, modifier la graine et
garder le palier intermédiaire. Regarder d'abord les poses locales.
Le dernier TQC reste à 0/20 à 80–120 m.

~~~powershell
$env:PYTHONPATH = (Resolve-Path players/hugo/runs/tqc-deps).Path
$tqc = "players/hugo/runs/tqc-phase0-palier1-s1-$(Get-Date -Format yyyyMMdd-HHmmss)"
& .\players\hugo\run.ps1 train_direct --algo tqc --phase 0 --seed 1 --braking --level 1 --bridge --high-starts --promotion-streak 2 --finish-focus --learning-rate 0.00003 --resume players/hugo/runs/essai-tqc-reprise-douce-1795963206232/final.zip --steps 32768 --block 8192 --full-check-interval 1 --out $tqc
~~~

## Commandes et campagnes complémentaires

### Avancement de l’environnement

| Étape | Travail réalisé | État |
|---|---|---|
| Descente verticale | Calcul de la poussée, du temps et de la vitesse au premier contact. Apprentissage sur deux observations. | Référence analytique et tests. |
| Scène 3D | Fusée libre, pont, mer, quatre jambes, tuyère orientable et télémétrie. | Rejeu MuJoCo des commandes manuelles et apprises. |
| Phase 0 | API Gymnasium, fins de vol, pilote de référence, agents résiduels et directs. | Seuil atteint avec PPO et SAC en commande directe. |
| Phase 1 | Glissières horizontales, vitesse relative au pont, curriculum et travail sur les appuis. | PPO direct à 87/100. Stabilisation après contact à améliorer. |
| Phase 2 | Réservoir de 50 kg, poussée minimale de 60 %, RCS sur trois axes et quatre pieds amortis. | PPO à évaluer avec les pieds amortis. |
| Phase 3 | Pilonnement ±0,50 m, roulis et tangage ±2,1°, sur la base de la phase 2. | PPO à réévaluer avec les pieds amortis. |
| Phase 4 | Vent moyen aléatoire, rafales bornées et traînée dans l’air relatif. | PPO à réévaluer avec les pieds amortis. |

Les pieds de Mathis coulissent sur 30 cm, avec un ressort de 35 kN/m et un amortissement de 6 kN·s/m.
Son PPO de phase 2 atteint 98/100 en phase 2 et 91/100 en phase 3. Le relais d’approche et de pose de
Quentin bascule à 2 m et atteint 100/100, 98/100 et 97/100 en phases 2, 3 et 4 sur son simulateur.
Les commandes de reproduction sont dans les README de [la branche de Mathis](https://github.com/Hugo-Rodrigues-Dev/rocket-landing-rl/blob/bfffb97/players/mathis/README.md) et
[Quentin](../../quentin/README.md#contrat-v2-avec-pieds-amortis).

Pour rejouer le relais de Quentin depuis `main`, lance la commande ci-dessous
depuis la racine du dépôt. Le rapport reste dans `players/hugo/runs/`.

```powershell
uv run --locked --all-packages python -m rocket_quentin.ppo.terminal_experiment evaluate players/quentin/models/ppo-terminal-p4.zip --phase 4 --contract-version v2 --physics suspended --split contract --batch-size 20 --wandb disabled --out "players/hugo/runs/quentin-v2-p4-$(Get-Date -Format yyyyMMdd-HHmmss).json"
```

### Journal visuel

| Scène | Ce qu’on peut observer | Rejeu |
|---|---|---|
| Descente verticale | Une poussée égale au poids conserve la vitesse. Le freinage la réduit avant le premier contact. | [Premier apprentissage vertical](#rejouer-le-premier-apprentissage-ppo) |
| Phase 0, barge fixe | Sur le départ 10 046, les deux agents résiduels récupèrent la pose perdue par le pilote seul. | [Comparaison dans la même fenêtre](#phase-0-complète-pilotage-assisté) |
| Phase 1, barge mobile | La télémétrie montre la vitesse du pont et le mouvement de la fusée à son contact. | [Rejeu de phase 1](#voir-la-phase-1-barge-mobile) |
| Phase 2, carburant | La jauge baisse pendant la poussée, avec l’état du moteur et la dérive du pont. | [Rejeu de phase 2](#voir-la-phase-2-barge-mobile-et-carburant) |

![Descente de phase 2 avec la télémétrie du moteur, du pont et du carburant](phase-2-telemetrie.png)

Départ de développement 7 400, extrait historique à 80 kg. Le vol complet se termine par une pose à 3,77 m du centre et conserve 26,14 kg. L’image montre la descente à 9 s.

### Lancer

Depuis la racine du dépôt, installe l’espace de travail puis compare les politiques publiées.

```powershell
uv sync --all-packages --locked
& .\players\hugo\run.ps1 demo_3d --mode compare --phase 0 --seed 10046
uv run --locked python -m rocket_hugo.training.train_direct --phase 0 --algo ppo --braking --official --model players/hugo/models/phase0-ppo-direct.zip
```

Le SAC direct de nuit se rejoue sur cette copie avec la sauvegarde locale suivante.

```powershell
$sac = 'players/hugo/runs/nuit-sac-20261129-230215/phase-0/validated.zip'
& .\players\hugo\run.ps1 train_direct --phase 0 --algo sac --braking --official --model $sac
```

#### Voir la phase 1, barge mobile

```powershell
$env:PYTHONPATH = (Resolve-Path players/hugo/src).Path
& .\players\hugo\run.ps1 demo_3d --mode compare --phase 1 --seed 7300
```

**F** fait défiler les phases 0 à 4 dans le visualiseur. Chaque changement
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
Voir la [fiche de phase 1](#phase-1) pour les limites physiques et les résultats.

#### Phases 3 et 4, vagues et vent

Le pont monte et descend de ±0,5 m à période de 8 s et bascule jusqu’à ±2,1° par axe. Le contact utilise le mouvement du point du pont sous la fusée. En phase 4, le vent courant alimente la traînée et entre dans l’observation. PPO commande la poussée, les deux angles de tuyère et les trois couples RCS. Le transfert ajoute les nouvelles entrées à poids nuls et initialise les commandes RCS au neutre si le modèle source en était dépourvu.

```powershell
& .\players\hugo\run.ps1 demo_3d --phase 3 --mode gimbal
& .\players\hugo\run.ps1 demo_3d --phase 4 --mode gimbal
```

Le premier essai avec pieds rigides affine le PPO local de phase 2 en phases 3 et 4.
Chaque reprise utilise le palier complet, le taux `3e-5`, `gamma=0.999` à 20 Hz et
quatre blocs de 4 096 décisions par graine. Le classement des sauvegardes utilise
20 départs de développement, puis le test officiel en utilise 100.

| Phase | Graine 0 | Graine 1 | Seuil du contrat |
|---|---:|---:|---:|
| 3 · Vagues | 13/100 | 13/100 | 80/100 |
| 4 · Vent | 15/100 | 16/100 | 75/100 |

Les quatre rapports `official.json`, les historiques et les modèles sont sous `players/hugo/runs/ppo-phases-3-4/`. Le réservoir était vide lors de 215 des 244 impacts durs. La campagne et le rejeu sans fenêtre ont été exécutés sous Linux via Docker, avec les dépendances verrouillées du dépôt.

#### Entraîner le PPO avec le RCS et les pieds amortis

Depuis la racine du dépôt, ces commandes reprennent le PPO historique et enchaînent
les phases 2 à 4. Le coût de 1 point par kilogramme brûlé reprend le réglage de Mathis.
Le budget proposé est de 131 072 décisions par phase pour une première comparaison.
Sur le poste de Hugo, l’image Docker locale `rocket-hugo-verification:local` fournit
le Python Linux avec les dépendances verrouillées. Les autres postes peuvent utiliser
directement `uv`.

```powershell
function Invoke-HugoPpo {
    uv run --locked --package rocket_hugo python -m rocket_hugo.training.train_direct @args
}
$source = 'players/hugo/runs/cone-smoke-p2-20261129-180457/best-full.zip'
if (-not (Test-Path $source)) { $source = 'players/hugo/models/phase0-ppo-direct.zip' }
$root = "players/hugo/runs/ppo-v2-amorti-$(Get-Date -Format yyyyMMdd-HHmmss)"
foreach ($phase in 2, 3, 4) {
    $run = "$root/phase-$phase"
    $options = @()
    if ($phase -eq 2) { $options += '--observe-deck-velocity' }
    Invoke-HugoPpo --algo ppo --phase $phase --seed 0 --level 7 --braking --high-starts --settle-focus --fuel-cost 1 --gamma 0.999 --learning-rate 0.00003 --steps 131072 --resume $source --out $run @options
    if ($LASTEXITCODE -ne 0) { break }
    $source = "$run/best-full.zip"
    Invoke-HugoPpo --algo ppo --phase $phase --braking --official --model $source --out "$run/official.json"
    if ($LASTEXITCODE -ne 0) { break }
}
```

Pour utiliser l’image locale, remplace le contenu de la fonction `Invoke-HugoPpo`
par la commande suivante.

```powershell
docker run --rm --mount "type=bind,source=$($PWD.Path),target=/work" -w /work rocket-hugo-verification:local /tmp/rocket-venv/bin/python -m rocket_hugo.training.train_direct @args
```

#### Voir la phase 2, barge mobile et carburant

```powershell
& .\players\hugo\run.ps1 demo_3d --phase 2 --mode gimbal
```

La démo démarre à 1 050 kg, dont 50 kg de carburant. La poussée brûle
`T / (300 × 9,81)` kg/s. Sous 60 % ou à réservoir vide, le moteur se coupe et
le RCS reste disponible pour la politique. Le transfert PPO ajoute trois sorties
RCS au neutre et initialise à zéro les poids des nouvelles mesures.
Ajoute `--legacy-phase2` pour rejouer l’ancienne scène à 80 kg.

#### Voir et exporter la télémétrie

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

#### Entraînement de nuit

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
est vérifié entre les blocs. Chaque phase écrit ses modèles et rapports dans
son dossier `phase-N/`. Chaque
contrôle officiel conserve son ZIP. `best-official.json` désigne le
checkpoint le mieux classé sur les 100 départs, même sous le seuil.

#### Tester un relais PPO pour la pose en phase 1

Le PPO existant pilote l'approche. Pendant la descente, à 2 m du pont et
avant tout appui, le spécialiste prend la main jusqu'à la fin. Les deux
réseaux commandent la poussée et la tuyère. La banque d'entraînement
conserve les états MuJoCo proches du pont, le temps déjà écoulé et la
vitesse cible de la barge. Elle utilise des graines distinctes des lots
de développement et du contrat.

```powershell
$approche = "players/hugo/runs/nuit-ppo-20261129-230053/phase-1/audit-matin-palier.zip"
$relais = "players/hugo/runs/relais-phase1-$(Get-Date -Format yyyyMMdd-HHmmss)"
& .\players\hugo\run.ps1 terminal_ppo collect --approach $approche --height 2 --count 256 --out "$relais/banque.npz"
& .\players\hugo\run.ps1 terminal_ppo train --approach $approche --bank "$relais/banque.npz" --seed 0 --steps 65536 --out "$relais/s0"
& .\players\hugo\run.ps1 terminal_ppo evaluate --approach $approche --specialist "$relais/s0/specialist.zip" --out "$relais/s0/developpement.json"
```

Le rapport compare le PPO seul au relais sur les mêmes départs complets.
Il indique les vols gagnés, perdus et ceux où le spécialiste prend la main.
Pour comparer plusieurs graines, répète l'entraînement avec les graines
1 et 2 dans `s1/` et `s2/`. Après sélection en développement, ajoute
`--official` à l'évaluation du candidat retenu pour rejouer les 100 départs
du contrat. Le simulateur applique les mêmes critères aux deux politiques.

```powershell
& .\players\hugo\run.ps1 demo_3d --mode learned --phase 1 --algo ppo --control direct --direct-level 7 --seed 7300 --model $approche --relay-model "$relais/s0/specialist.zip" --gif "$relais/s0/relais-7300.gif"
```

#### Suivre la validation de PPO en phase 1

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

#### Guidage par cône sans pilote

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

#### Comparer avec la recette complète de Mathis

`train_mathis` importe le paquet `rocket_mathis` de l’environnement Python.
Le paquet est disponible dans l’espace de travail après fusion de sa branche.
Le lanceur réutilise son simulateur à 10 Hz, ses observations, son curriculum
et son entraînement parallèle pour l’ablation en phases 0 et 1. La poussée demandée par le réseau reste
appliquée après le premier contact. L'évaluation conserve les critères du
simulateur de Mathis. Les modèles et le rapport sont enregistrés dans
`players/hugo/runs/mathis-sans-coupure/`.

#### Phase 0 complète, pilotage assisté

PPO et SAC franchissent le seuil du contrat avec **98 poses sur 100 chacun**. Les réseaux
apprennent des corrections sur les trois commandes d'un pilote manuel. Le pilote seul obtient
97 poses et la meilleure précision. Les modèles évalués sont dans `models/`. Voir la
[fiche de phase 0](#phase-0) pour les métriques, les résultats par graine et les
commandes pour évaluer ou rejouer PPO et SAC. Les premiers résultats et les commandes MuJoCo
pour les agents en commande directe figurent dans la [section Curriculum 3D](#curriculum-3d-sans-pilote).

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

#### Entraîner environ 100 000 décisions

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

#### Laisser l'entraînement tourner jusqu'à Ctrl+C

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

##### Comparer les agents autonomes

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
.\.venv\Scripts\python.exe -m rocket_hugo.training.train_landing --algo ppo --seed 2 --snapshot-every 2048 --out players/hugo/runs/phase0-history-ppo
.\.venv\Scripts\python.exe -m rocket_hugo.training.train_landing --algo sac --seed 1 --snapshot-every 2048 --out players/hugo/runs/phase0-history-sac
```

Les historiques de phase 1 se recréent de la même façon avec les graines des deux candidats :

```powershell
.\.venv\Scripts\python.exe -m rocket_hugo.training.train_landing --phase 1 --algo ppo --seed 2 --snapshot-every 2048 --out players/hugo/runs/phase1-history-ppo
.\.venv\Scripts\python.exe -m rocket_hugo.training.train_landing --phase 1 --algo sac --seed 1 --snapshot-every 2048 --out players/hugo/runs/phase1-history-sac
```

Le visualiseur indique les versions effectivement disponibles. Sans les dossiers d'historique,
il reste possible de comparer les deux modèles finaux dans `models/`.

Le mode `compare` démarre en **phase 0** par défaut. Ses modèles et ses versions restent
distincts de ceux de la phase 1. Tu peux spécifier `--phase 0` ou y revenir avec **F**.

#### Rejouer le premier apprentissage PPO

Depuis la racine du dépôt, avec PyTorch et Stable-Baselines3 installés dans `.venv` :

```powershell
$env:PYTHONPATH = (Resolve-Path players/hugo/src).Path
.\.venv\Scripts\python.exe -m rocket_hugo.demos.replay_vertical --run players/hugo/runs/vertical-ppo-s0 --seed 5100
```

La fenêtre s'ouvre en pause. Appuie sur `P` pour jouer un vol entier, ou sur `N` pour observer
chaque décision. `1` sélectionne le réseau avant entraînement, `2` à `5` les versions successives.
`R` rejoue la version courante. Tous les réseaux voient le même départ. Pour obtenir les issues
dans le terminal, ajoute `--headless`.

Sur cet exercice, l'agent part entre 1 et 6 m du pont et n'observe que la hauteur et la vitesse.
Il ne contrôle que la poussée. Une arrivée à moins de 0,2 m/s compte comme un contact doux.
La scène 3D affiche la trajectoire calculée par le modèle vertical analytique qui a servi à
l'entraînement. Les résultats de la phase 0 complète sont mesurés à part dans le simulateur 3D sur 100 graines.

Les versions et les résultats sont dans `players/hugo/runs/`, un dossier local ignoré par Git.
Pour reproduire un essai dans un nouveau dossier :

```powershell
.\.venv\Scripts\python.exe -m rocket_hugo.ppo.train_vertical --seed 0 --out players/hugo/runs/vertical-ppo-repro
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

#### Voir la scène 3D de Hugo

Depuis la racine, après `uv sync --all-packages --locked` :

```powershell
uv run --locked python -m rocket_hugo.demos.demo_3d --mode brake
uv run --locked python -m rocket_hugo.demos.demo_3d --mode freefall
uv run --locked python -m rocket_hugo.demos.demo_3d --mode gimbal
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
    uv run --no-project --python 3.12 --with mujoco==4.0.1 --with gymnasium==1.4.0 python -m rocket_hugo.demos.demo_3d --mode brake
} finally {
    Pop-Location
}
```

Pour inspecter la scène seule, ouvre [MuJoCo Studio dans le navigateur](https://live.mujoco.org/)
et dépose `players/hugo/src/rocket_hugo/simulation/assets/scene.xml`. La scène s'ouvre avec la gravité et les contacts.
Le programme Python `demo_3d` est nécessaire pour voir les scénarios de freinage et de tuyère.

#### Première expérience : descente verticale

Depuis la racine du dépôt, après `uv sync --all-packages --locked` :

```powershell
uv run --locked python -m rocket_hugo.demos.demo_vertical
uv run --locked pytest players/hugo
```

La démo compare trois commandes depuis le même départ : 100 m au-dessus du pont, à −10 m/s.
Le modèle vertical utilise uniquement la bibliothèque standard et peut aussi se lancer depuis la racine sans
installer la pile d'entraînement :

```powershell
Push-Location players/hugo/src
try { python -m rocket_hugo.demos.demo_vertical } finally { Pop-Location }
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
les quatre contacts et les règles complètes de fin d'épisode, implémentés dans le simulateur 3D.
