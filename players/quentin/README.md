# Quentin

Environnement et agents de Quentin. Voir le [contrat](../../CONTRACT.md) pour le problème et les critères.

La [fiche du modèle de référence](MODELE_REFERENCE.md) décrit le relais à 2 m, ses hyperparamètres et ses résultats sur les cinq phases.

## Relais à 2 m de référence

Le [checkpoint de référence](models/ppo-terminal-p4-rcs-approach.zip) contient les
deux agents PPO grouped. Le premier agent, sélectionné à 131 072 décisions sur la
campagne de vol complet en phase 2, commande le moteur, la tuyère et le RCS dès
le départ lorsque le contrat les autorise. Le spécialiste d’origine reprend la
main à 2 m. Le moteur reste en commande libre. Les deux agents pilotent à 10 Hz.

| Contrat v2 avec pieds amortis | Phase 0 | Phase 1 | Phase 2 | Phase 3 | Phase 4 |
|---|---:|---:|---:|---:|---:|
| Relais de référence, RCS dès l’approche | 100/100 | 100/100 | 100/100 | 95/100 | 96/100 |
| Relais avec le premier agent d’origine | 100/100 | 100/100 | 100/100 | 98/100 | 97/100 |

Le spécialiste a exactement les mêmes poids dans les deux ZIP. Avec le nouvel
agent d’approche, les 96 poses de phase 4 se terminent moteur coupé, à 1,14 m
du centre en médiane et avec 12,51 kg de carburant restant en moyenne.
Le [checkpoint du relais précédent](models/ppo-terminal-p4.zip) reste disponible
pour reproduire les comparaisons historiques.

Depuis la racine du dépôt, rejouer les 100 départs officiels par phase.

```powershell
$out = 'players/quentin/runs/reference-2m-rcs'
New-Item -ItemType Directory -Force $out | Out-Null
foreach ($phase in 0..4) {
    uv run --locked --all-packages python -m rocket_quentin.ppo.terminal_experiment evaluate `
        players/quentin/models/ppo-terminal-p4-rcs-approach.zip --phase $phase `
        --contract-version v2 --physics suspended --split contract --motor free --batch-size 20 `
        --out "$out/phase-$phase.json"
}
```

[Checkpoint des deux agents sur W&B](https://forge.coreweave.com/wandb/quentin-bouchot-cpe-lyon-formation-continue/rocket-landing-rl/artifacts/model/ppo-terminal-p4-rcs-approach/v0) · [Comparaison des cinq phases sur W&B](https://forge.coreweave.com/wandb/quentin-bouchot-cpe-lyon-formation-continue/rocket-landing-rl/runs/quentin-reference-2m-rcs)

## Suivi des entraînements dans W&B

La [vue Quentin – Entraînements](https://forge.coreweave.com/wandb/quentin-bouchot-cpe-lyon-formation-continue/rocket-landing-rl?nw=f1b6u69zqpo)
affiche les entraînements avec le tag `quentin-training` et leurs courbes de
curriculum, de développement et d’optimisation. Sur les nouveaux PPO du relais,
les sondes de développement alimentent `eval/` au nombre réel de décisions.
`rollout/` suit les épisodes vus par l’agent et `train/` les mises à jour du PPO.
Les journaux historiques récupérés sont dans l’onglet Files du run d’origine.

Après `wandb login`, les commandes d’entraînement utilisent par défaut
`--wandb auto` et publient les checkpoints sélectionnés et les poids finaux
comme artefacts `model`. Sans identifiant, les runs restent en local pour une
synchronisation ultérieure. Les évaluations et profils indépendants restent
locaux par défaut. `WANDB_ENTITY` permet de choisir une autre équipe.

Utilise `--wandb offline` pour enregistrer localement ou `--wandb disabled` pour
désactiver le suivi d’une commande. Pour envoyer un run enregistré hors ligne
depuis la racine du dépôt, indique son dossier `offline-run-…` réel.

```powershell
uv run --no-sync wandb sync --entity quentin-bouchot-cpe-lyon-formation-continue --project rocket-landing-rl <dossier-offline-run>
```

Les rapports et journaux historiques sont réunis dans
[l’archive W&B](https://forge.coreweave.com/wandb/quentin-bouchot-cpe-lyon-formation-continue/rocket-landing-rl/artifacts/experiment-reports/quentin-experiment-reports/v0).
Le [run d’import](https://forge.coreweave.com/wandb/quentin-bouchot-cpe-lyon-formation-continue/rocket-landing-rl/runs/quhist-3cc267cd4df3)
affiche les résultats du relais à 2 m sur les cinq phases et la comparaison de
houle à ±3° et ±2,1°. Ces essais ont la configuration du simulateur de Quentin à
leur date d’exécution. Le test à ±2,1° a uniquement modifié l’amplitude des vagues.
La validation sous le nouveau contrat demande aussi le réservoir de 50 kg et le
RCS dès la phase 2, entre autres.

## Contrat v2 avec pieds amortis

Les quatre vérins reprennent le montage de Mathis au commit `3348298`.
Chaque pied coulisse verticalement dans le repère de la fusée sur 30 cm.
Le ressort a une raideur de 35 kN/m et une précontrainte de 2 cm.
L’amortissement vaut 6 kN·s/m. La masse totale à vide reste de 1 000 kg
et la géométrie des pieds déployés conserve la hauteur d’origine.
Le comparatif pieds rigides et amortis utilise le même intégrateur et le même pas de 5 ms.

Le contrat v2 fixe le réservoir à 50 kg et active le RCS dès la phase 2.
La houle combine un pilonnement de ±0,50 m et un roulis et tangage de ±2,1° par axe.
Les issues sont vérifiées à chaque décision. La pose exige quatre contacts
effectifs et les vitesses relatives du contrat. Un premier contact avant 30 s
donne jusqu’à 2 s de stabilisation. Les poids sont gelés et les deux relais
pilotent à 10 Hz. Le pilote d’approche commande le moteur et la tuyère.
Au relais à 2 m, le spécialiste commande aussi le RCS quand la phase le permet.

| Politique, pieds amortis | Phase 0 | Phase 1 | Phase 2 | Phase 3 | Phase 4 |
|---|---:|---:|---:|---:|---:|
| Relais à 2 m avec le premier agent d’origine | 100/100 | 100/100 | 100/100 | 98/100 | 97/100 |
| Stabilisation, graine 0 | 100/100 | 100/100 | 100/100 | 96/100 | 96/100 |

| Phase 4 | Poses rigides → amorties | Écart médian au centre | Vitesse verticale au contact | Carburant à la pose |
|---|---:|---:|---:|---:|
| Relais à 2 m avec le premier agent d’origine | 98 → 97 | 1,031 → 0,978 m | 1,221 → 1,223 m/s | 15,82 → 15,57 kg |
| Stabilisation, graine 0 | 98 → 96 | 1,070 → 0,962 m | 1,303 → 1,335 m/s | 15,91 → 15,66 kg |

En phase 4, les deux témoins rigides ont deux sorties de zone. Avec les pieds
amortis, le relais avec le premier agent d’origine a trois sorties de zone et la stabilisation
trois sorties de zone et un atterrissage dur. Les moyennes de carburant sont
calculées sur les poses réussies. Les 12 rapports par graine et les graphiques
sont disponibles dans le [projet W&B](https://forge.coreweave.com/wandb/quentin-bouchot-cpe-lyon-formation-continue/rocket-landing-rl)
en recherchant `contract-v2`. Les runs nommés `diagnostic-heave-0p35`
documentent le premier réglage du pilonnement et sont exclus du tableau.

Depuis la racine du dépôt, ces commandes rejouent les deux relais sur les graines
10000 à 10099. Utiliser `--physics reference` pour le témoin rigide.

```powershell
$runs = 'players/quentin/runs/grouped/terminal-landing'
$models = @{
    reference = 'players/quentin/models/ppo-terminal-p4.zip'
    stabilisation = "$runs/overnight-20261202/ppo-terminal-p4-support-s0.zip"
}
$out = "$runs/contract-v2-reproduction"
New-Item -ItemType Directory -Force $out | Out-Null
foreach ($model in $models.Keys) {
    foreach ($phase in 0..4) {
        uv run --locked python -m rocket_quentin.ppo.terminal_experiment evaluate $models[$model] `
            --phase $phase --contract-version v2 --physics suspended --split contract --batch-size 20 `
            --out "$out/$model-p$phase-suspended.json"
    }
}
```

## Comparatif des agents résiduels

Le pilote seul sert de référence commune à SAC et PPO. Pour chaque
algorithme, on compare le modèle initial de phase 0 au modèle entraîné
directement en phase 4. Les modèles de phase 0 corrigent le moteur et
la tuyère dans les cinq phases. En phase 4, les modèles entraînés sur
cette phase corrigent aussi les trois axes du RCS. La commande de base
vient du pilote dans chaque cas.

Pour rejouer un modèle de phase 4 sur une phase précédente, on conserve
ses 31 entrées. Les grandeurs absentes sont remplacées par du vent et
des vitesses nuls, un pont horizontal et zéro carburant dans les phases
sans réservoir. Les trois sorties RCS sont ignorées tant que le simulateur
ne dispose pas de ces actionneurs. Les poids restent gelés.

| Politique de référence | Phase 0 | Phase 1 | Phase 2 | Phase 3 | Phase 4 |
|---|---:|---:|---:|---:|---:|
| Pilote seul | 100/100 | 100/100 | 100/100 | 95/100 | 98/100 |
| SAC résiduel initial, entraîné en phase 0 | 100/100 | 99/100 | 100/100 | 96/100 | 98/100 |
| PPO résiduel initial, entraîné en phase 0 | 100/100 | 100/100 | 100/100 | 95/100 | 98/100 |
| SAC résiduel entraîné en phase 4 | 100/100 | 100/100 | 100/100 | 92/100 | 97/100 |
| PPO résiduel entraîné en phase 4 | 100/100 | 100/100 | 100/100 | 95/100 | 98/100 |

Les deux modèles entraînés en phase 4 valident les cinq phases avec les
mêmes poids. En phase 3, SAC compte six sorties de zone et deux délais
écoulés. PPO compte cinq sorties de zone. Les rapports par départ sont
conservés dans `runs/p4-transfer/`.

### Résultats officiels de phase 4

| Politique | Poses | Distance médiane | Vitesse verticale moyenne au contact | Inclinaison moyenne au contact | Carburant restant moyen | Échecs |
|---|---:|---:|---:|---:|---:|---|
| Pilote seul | 98/100 | 0,724 m | 0,804 m/s | 3,015° | 40,39 kg | 2 hors zone |
| SAC résiduel initial (phase 0) | 98/100 | 0,719 m | 0,789 m/s | 3,006° | 40,23 kg | 2 hors zone |
| SAC résiduel (phase 4, graine 0) | 97/100 | 0,672 m | 0,952 m/s | 3,033° | 40,79 kg | 3 hors zone |
| PPO résiduel initial (phase 0) | 98/100 | 0,683 m | 0,835 m/s | 3,017° | 40,34 kg | 2 hors zone |
| PPO résiduel (phase 4, graine 2) | 98/100 | 0,700 m | 0,906 m/s | 2,947° | 40,61 kg | 2 hors zone |

Les deux modèles de phase 4 retenus ont appris pendant 32 768 décisions.
PPO égale le pilote en nombre de poses et gagne 2,4 cm en précision
médiane. SAC gagne 5,2 cm et compte un échec de plus. Les deux modèles
touchent le pont plus vite que le pilote. Les corrections de couple RCS
sont mesurées à 36,7, 36,7 et 4,9 N·m en valeur absolue moyenne pour SAC,
et à 24,7, 9,7 et 5,7 N·m pour PPO.

Les poids retenus sont dans [`models/`](models/). Les commandes suivantes
rejouent les 100 départs du contrat depuis la racine du dépôt.

```powershell
uv run --locked python -m rocket_quentin.residual.experiment evaluate --algo pilot --phase 4 --split official
foreach ($algo in 'sac', 'ppo') {
    foreach ($phase in 0..4) {
        uv run --locked python -m rocket_quentin.residual.experiment evaluate --algo $algo --phase $phase --policy-phase 0 --model "players/quentin/models/$algo-residual-p0.zip" --split official
        uv run --locked python -m rocket_quentin.residual.experiment evaluate --algo $algo --phase $phase --policy-phase 4 --model "players/quentin/models/$algo-residual-p4.zip" --split official
    }
}
```

## Reproduire le RL résiduel d’Hugo

L’expérience reprend le protocole de phase 0 d’Hugo au commit `e8d302e`.
Elle utilise la scène MuJoCo et le pilote latéral de Quentin. Le réseau
voit les 19 mesures dans l’ordre et aux échelles d’Hugo. On mesure la
position et la vitesse à un point central situé à hauteur des pieds de
notre fusée. Le pilote continue à lire les observations de Quentin.

La correction est multipliée par `0.12`, `0.22`, `0.22`, ajoutée aux
commandes du pilote et bornée à `[-1, 1]`. La coupure moteur du pilote a
priorité. La récompense d’Hugo donne +100 à la pose, −100 aux autres
fins physiques, −25 au délai, puis déduit à chaque décision
`0.015 + 0.001 × min(distance, 30)`. Une pose ajoute
`10 × exp(−distance) − 2 × |vitesse verticale au premier contact|`.

### Évaluation à 100 départs officiels

| Politique dans la scène de Quentin | Poses | Écart médian au centre | Vitesse verticale moyenne à l’impact | Inclinaison moyenne à l’impact |
|---|---:|---:|---:|---:|
| Pilote seul | 100/100 | 0,163 m | 0,766 m/s | 0,652° |
| Pilote + poids PPO d’Hugo, transfert sans entraînement | 100/100 | 0,173 m | 0,764 m/s | 0,663° |
| Pilote + poids SAC d’Hugo, transfert sans entraînement | 100/100 | 0,201 m | 0,749 m/s | 0,615° |
| Pilote + PPO réentraîné, graine 2 | 100/100 | 0,142 m | 0,749 m/s | 0,629° |
| Pilote + SAC réentraîné, graine 0 | 100/100 | 0,163 m | 0,703 m/s | 0,598° |

Les six réentraînements ont obtenu 20/20 sur les graines de développement
7200 à 7219. La distance médiane départage les candidats avant l’évaluation
déterministe sur les graines 10000 à 10099. Le pilote seul étant déjà à
100/100, le taux de réussite est au plafond. Les gains observés concernent
la précision pour PPO et la vitesse au contact pour SAC. Le pilote est actif
pendant chaque évaluation de cette série.

### Commandes

On garde les réglages d’Hugo et 8 192 décisions par graine, sans curriculum.
Les journaux W&B hors ligne, les snapshots à partir de la décision zéro et
les rapports par départ sont conservés dans le dossier du run.

```powershell
$out = 'players/quentin/runs/rh-repro'
foreach ($algo in 'ppo', 'sac') {
    foreach ($seed in 0, 1, 2) {
        uv run --locked python -m rocket_quentin.residual.experiment train --algo $algo --seed $seed --out "$out/$algo-s$seed"
    }
    uv run --locked python -m rocket_quentin.residual.experiment evaluate --algo $algo --candidates "$out/$algo-s0" "$out/$algo-s1" "$out/$algo-s2" --split official --out "$out/retrained-$algo.json"
}
uv run --locked python -m rocket_quentin.residual.experiment evaluate --algo pilot --split official --out "$out/pilot.json"
```

Pour évaluer un poids d’Hugo sans l’entraîner, utilise `evaluate --algo ppo`
ou `evaluate --algo sac` avec `--model <fichier.zip> --split official`.

<details>
<summary>Historique des essais d’affinage et d’autonomie avec SAC</summary>

### Transférer 10 % de la commande à SAC

On reprend le checkpoint SAC résiduel de la graine 0. La commande appliquée
est composée à 90 % de l’action résiduelle habituelle et à 10 % de l’action
directe du réseau. Lorsque le pilote coupe le moteur, la part directe peut
encore demander de la poussée. Chaque graine repart du même checkpoint et
collecte ses nouvelles expériences dans un tampon de rejeu vide. La scène,
les départs et la récompense suivent le protocole résiduel ci-dessus.

Les rapports locaux comparent le pilote, le réseau résiduel, les poids
résiduels gelés dans le nouveau mélange et trois affinages de 8 192 pas.
L’évaluation `transfer` utilise les 100 graines 24800 à 24899, différentes
des graines du test officiel.

| Politique | Poses | Distance médiane au centre | Vitesse verticale moyenne au premier contact |
|---|---:|---:|---:|
| Pilote seul | 100/100 | 0,108 m | 0,762 m/s |
| SAC résiduel initial | 100/100 | 0,122 m | 0,694 m/s |
| 10 % de commande directe, poids gelés | 100/100 | 0,169 m | 0,670 m/s |
| 10 % réentraîné, graine 0 | 99/100 | 0,262 m | 1,111 m/s |
| 10 % réentraîné, graine 1 | 100/100 | 0,383 m | 0,706 m/s |
| 10 % réentraîné, graine 2 | 100/100 | 0,350 m | 0,576 m/s |

L’unique échec est une sortie de zone avec la graine 0. Les trois
affinages ont une distance médiane plus élevée que le modèle gelé.
La graine 2 améliore en revanche la vitesse au premier contact.
Les rapports par départ se trouvent dans `players/quentin/runs/rt10/`.

```powershell
$initial = 'players/quentin/runs/rh0/sac-s0/model.zip'
$out = 'players/quentin/runs/rt10-repro'
foreach ($seed in 0, 1, 2) {
    uv run --locked python -m rocket_quentin.residual.experiment train --algo sac --seed $seed --direct-share 0.1 --resume $initial --out "$out/sac-s$seed"
    uv run --locked python -m rocket_quentin.residual.experiment evaluate --algo sac --direct-share 0.1 --split transfer --model "$out/sac-s$seed/model.zip" --out "$out/sac-s$seed-transfer.json"
}
```

### Affiner SAC avec un taux d’apprentissage réduit

On repart du même checkpoint SAC résiduel et on réduit le taux
d’apprentissage de `0.0003` à `0.0001`, avec la même récompense. Trois
graines sont entraînées dans chaque mode, résiduel et 10 % de commande
directe, pendant 8 192 décisions. À chaque mode, on choisit parmi les
snapshots de 0, 2 048, 4 096 et 8 192 décisions sur les graines 7200 à 7219,
d’abord par nombre de poses, puis par distance médiane au centre.
Le lot `refinement` de 24900 à 24999 sert à comparer les modèles retenus
aux poids gelés et au pilote seul. Les graines officielles restent à part.

| Politique | Poses | Écart médian au centre | Vitesse verticale moyenne au premier contact |
|---|---:|---:|---:|
| Pilote seul | 100/100 | 0,081 m | 0,772 m/s |
| SAC résiduel initial | 100/100 | 0,125 m | 0,708 m/s |
| SAC résiduel affiné, graine 2 | 100/100 | 0,151 m | 0,749 m/s |
| 10 % de commande directe, poids gelés | 100/100 | 0,184 m | 0,704 m/s |
| 10 % de commande directe, SAC affiné, graine 1 | 100/100 | 0,135 m | 0,917 m/s |

Les deux candidats viennent du checkpoint à 8 192 décisions. L’affinage à
10 % améliore le centrage sur le nouveau lot, avec un contact plus rapide.
Les résultats et les classements de développement sont dans `runs/rlr1/`.

```powershell
$initial = 'players/quentin/runs/rh0/sac-s0/model.zip'
$out = 'players/quentin/runs/rlr-repro'
foreach ($level in 0, 10) {
    $share = if ($level -eq 0) { '0' } else { '0.1' }
    foreach ($seed in 0, 1, 2) {
        uv run --locked python -m rocket_quentin.residual.experiment train --algo sac --seed $seed --direct-share $share --learning-rate 0.0001 --resume $initial --out "$out/a$level-s$seed"
    }
    uv run --locked python -m rocket_quentin.residual.experiment evaluate --algo sac --direct-share $share --candidates "$out/a$level-s0" "$out/a$level-s1" "$out/a$level-s2" --checkpoint-steps 0 2048 4096 8192 --split refinement --out "$out/selected-a$level.json"
}
```

### Rejouer les cinq politiques sur les phases 0 à 4

Le pilote seul et les quatre politiques SAC de la comparaison précédente
sont joués en mode déterministe sur les graines officielles 10000 à 10099
de chaque phase. Les poids sont gelés. Dans les phases 1 à 4, le pilote
reçoit les observations natives de sa phase. Le réseau retrouve ses 19
entrées de phase 0 avec des mesures relatives au pont courant. En phase 4,
le pilote commande les trois axes du RCS. Le réseau agit sur la poussée et
les deux angles de tuyère uniquement, comme en phase 0.

| Politique | Phase 0 | Phase 1 | Phase 2 | Phase 3 | Phase 4 | Total |
|---|---:|---:|---:|---:|---:|---:|
| Pilote seul | 100/100 | 100/100 | 100/100 | 95/100 | 98/100 | 493/500 |
| SAC résiduel initial | 100/100 | 99/100 | 100/100 | 96/100 | 98/100 | 493/500 |
| SAC résiduel affiné | 100/100 | 99/100 | 100/100 | 92/100 | 97/100 | 488/500 |
| 10 % de commande directe, poids gelés | 100/100 | 99/100 | 100/100 | 95/100 | 97/100 | 491/500 |
| 10 % de commande directe, SAC affiné | 100/100 | 98/100 | 99/100 | 91/100 | 90/100 | 478/500 |

Les cinq politiques dépassent les seuils du contrat. À 10 %, les poids
gelés réussissent autant de poses en phase 0 et davantage en phases 1 à 4.
Leur vitesse moyenne au contact est plus faible dans les cinq phases.
L’écart de réussite est le plus grand en phase 4, où le modèle affiné
compte neuf sorties de zone et un atterrissage dur. Les 25 rapports par
départ et le tableau des mesures sont dans `players/quentin/runs/rp-all/`.

Pour rejouer un modèle, choisis son ZIP et sa part de commande directe.
Le pilote seul utilise `--algo pilot` sans fichier de modèle.

```powershell
$checkpoint = 'players/quentin/runs/rlr1/a10-s1/model.zip'
foreach ($phase in 0..4) {
    uv run --locked python -m rocket_quentin.residual.experiment evaluate --algo sac --phase $phase --direct-share 0.1 --model $checkpoint --split official
}
```

</details>

### Entraîner SAC et PPO résiduels directement en phase 4

Le réseau de phase 4 observe 31 valeurs, dont la vitesse de la barge, le
carburant, l’orientation et le mouvement du pont, et le vent courant. Il
donne six corrections. Les trois premières suivent les coefficients
`0.12, 0.22, 0.22` de la phase 0. Pour le RCS, le coefficient `0.22`
autorise jusqu’à 220, 220 et 22 N·m de correction sur les trois axes
avant saturation. Quand le pilote coupe le moteur principal, le réseau
peut toujours corriger le RCS.

Pour chaque algorithme, trois graines apprennent 8 192 décisions à partir
de poids aléatoires. La récompense et les réglages de l’expérience
résiduelle de phase 0 sont repris. On sélectionne le candidat sur 20
départs de développement de phase 4, puis on le rejoue sur les 100 départs
officiels de cette phase.

```powershell
foreach ($algo in 'sac', 'ppo') {
    $out = "players/quentin/runs/r4-$algo-repro"
    foreach ($seed in 0, 1, 2) {
        uv run --locked python -m rocket_quentin.residual.experiment train --algo $algo --phase 4 --seed $seed --out "$out/s$seed"
    }
    uv run --locked python -m rocket_quentin.residual.experiment evaluate --algo $algo --phase 4 --policy-phase 4 --candidates "$out/s0" "$out/s1" "$out/s2" --split official --out "$out/selected.json"
}
```

Les six candidats ont réussi 20 essais de développement sur 20. La
distance médiane au centre a départagé les graines.

| Algorithme | Graine 0 | Graine 1 | Graine 2 | Graine retenue |
|---|---:|---:|---:|---:|
| SAC | 0,796 m | 0,814 m | 0,811 m | 0 |
| PPO | 0,848 m | 0,756 m | 0,808 m | 1 |

Sur les 100 départs officiels, SAC obtient 95 poses, avec une distance
médiane de 0,767 m et un contact à 1,127 m/s en moyenne. PPO obtient
98 poses, avec une distance médiane de 0,763 m et un contact à 0,928 m/s.
Couper uniquement les corrections RCS de ce premier SAC laisse les mêmes
95 départs réussir et augmente de 4,2 cm la distance médiane au centre.
Les poids et les rapports sont conservés dans `runs/r4/` et `runs/r4-ppo/`.

#### Vérifier si un entraînement plus long améliore la phase 4

On garde la même récompense, le même pilote et les mêmes limites de
correction. On entraîne trois nouveaux modèles par algorithme pendant
32 768 décisions. On compare leurs checkpoints finaux au modèle déjà
retenu à 8 192 décisions sur 100 départs distincts (graines 24 800 à
24 899, option `--split transfer`). Le nombre de poses puis la distance
médiane au centre départagent ces quatre candidats par algorithme. Les
départs officiels restent réservés à la mesure finale.

```powershell
$out = 'players/quentin/runs/r4-long-repro'
foreach ($algo in 'sac', 'ppo') {
    foreach ($seed in 0, 1, 2) {
        $run = "$out/$algo-s$seed"
        uv run --locked python -m rocket_quentin.residual.experiment train --algo $algo --phase 4 --seed $seed --steps 32768 --out $run
        uv run --locked python -m rocket_quentin.residual.experiment evaluate --algo $algo --phase 4 --policy-phase 4 --model "$run/model.zip" --split transfer --out "$run/selection.json"
    }
}
```

| Algorithme | Candidat à 8 192 décisions | Graine 0 à 32 768 | Graine 1 à 32 768 | Graine 2 à 32 768 | Modèle retenu |
|---|---:|---:|---:|---:|---|
| SAC | 94/100 | 97/100 | 96/100 | 95/100 | Graine 0 |
| PPO | 95/100 | 98/100 | 97/100 | 98/100 | Graine 2 |

Le pilote seul réussit 97/100 sur ce lot. À égalité de réussite entre les
deux PPO, la graine 2 est plus précise (0,795 m de distance médiane contre
0,880 m). Les rapports et le classement sont dans `runs/r4-long/`.

## Comparer PPO à SAC en phase 0

PPO collecte 2 000 décisions par mise à jour, puis optimise sa politique sur
ces trajectoires pendant dix époques. Cette expérience reprend les conditions
du lot SAC de nuit avec la récompense `progress`, le curriculum `intermediate`,
20 % de départs du palier précédent et trois graines de 750 000 pas chacune.

```powershell
foreach ($seed in 0, 1, 2) {
    uv run --locked python -m rocket_quentin.ppo.train_ppo --phase 0 --seed $seed --steps 750000 --reward progress --curriculum intermediate --previous-level-share 0.2 --eval-every 10000 --probe-every 50000 --probe-levels 0.2 0.5 1.0
}
```

Pour évaluer un checkpoint PPO sur les départs complets de développement,
remplace `$checkpoint` par le dossier contenant les deux fichiers du modèle.

```powershell
uv run --locked python -m rocket_quentin.evaluate --algorithm ppo --phase 0 --development-level 1 --run-dir "$checkpoint"
```

Les deux algorithmes sont évalués sur les graines 5100 à 5119 aux difficultés
fixes 0,20, 0,50 et 1,00, tous les 50 000 pas. Le lot SAC de référence utilise
les mêmes trois graines d’entraînement, la même récompense `progress` et le
même curriculum. Avec SAC, le meilleur score est de 19/20 au niveau 0,50
et de 1/20 aux départs complets. Chaque score correspond au meilleur
checkpoint observé au niveau indiqué, tous runs confondus.

Sur le jeu de comparaison au niveau 0,20, PPO obtient 20/20 pour les
trois graines aux checkpoints de 50 000 et 100 000 pas. SAC obtient
17/20, 12/20 et 16/20 à 50 000 pas, puis 20/20, 18/20 et 19/20 à
100 000 pas. Aux niveaux 0,50 et 1,00, les deux lots sont à 0/20 pour
ces deux checkpoints sur toutes les graines.

### PPO avec un coût du temps

L’option `--step-cost 0.05` retranche 0,05 à chaque récompense reçue pendant
l’entraînement, y compris à la dernière décision de chaque épisode.
Pour reproduire cet essai, ajoute l’option à la commande PPO ci-dessus.
Les départs, les critères de réussite et la procédure d’évaluation restent
ceux du lot témoin. On compare les poses, les délais dépassés et les
échecs physiques sur les mêmes graines.

| Graine | Poses au palier 0,50 sans coût | Poses au palier 0,50 avec coût | Délais sans coût | Délais avec coût |
|---|---:|---:|---:|---:|
| 0 | 0/20 | 0/20 | 13/20 | 8/20 |
| 1 | 6/20 | 15/20 | 1/20 | 0/20 |
| 2 | 0/20 | 0/20 | 4/20 | 13/20 |

À 750 000 pas, le coût améliore le total des poses de 6/60 à 15/60.
Le gain final vient de la graine 1, dont le meilleur checkpoint à ce
palier atteint 18/20 à 700 000 pas. À 300 000 pas, la même graine réussit
25/40 avec le coût et 0/40 sans coût sur les graines 24600 à 24639.
Sur les départs complets, le meilleur checkpoint avec coût obtient 1/20
et tous les modèles finaux des deux lots obtiennent 0/20.

### SAC avec le même coût du temps

On reteste `--step-cost 0.05` avec SAC, à 750 000 pas, avec la récompense
`progress`, le curriculum `intermediate` et les mêmes graines que le lot SAC
témoin. Les scores au palier 0,50 sont mesurés sur les mêmes 20 départs.

| Graine | Poses finales sans coût | Poses finales avec coût | Meilleur checkpoint sans coût | Meilleur checkpoint avec coût |
|---|---:|---:|---:|---:|
| 0 | 4/20 | 15/20 | 19/20 | 17/20 |
| 1 | 16/20 | 20/20 | 18/20 | 20/20 |
| 2 | 0/20 | 0/20 | 17/20 | 6/20 |

Sur ces 60 départs, les délais dépassés passent de 24 à 11 et les
atterrissages durs ou crashs de 1 à 6. Sur les départs complets, tous les
modèles finaux donnent 0/20 et aucun checkpoint avec coût ne réussit de pose.

### Diagnostic des départs difficiles en phase 0

Deux checkpoints choisis pour leurs résultats au palier 0,50 ont été
rejoués sur 30 nouvelles graines, de 24700 à 24729. Pour chaque graine,
on utilise le même départ intermédiaire et on remplace les mesures
initiales indiquées par celles du départ complet correspondant.

| Condition de départ | SAC sans coût, graine 0 à 500 000 pas | PPO avec coût, graine 1 à 700 000 pas |
|---|---:|---:|
| Palier 0,50 | 27/30 | 29/30 |
| Altitude complète seule | 0/30 | 0/30 |
| Vitesse verticale complète seule | 21/30 | 26/30 |
| Décalage horizontal complet seul | 1/30 | 2/30 |
| Vitesse horizontale complète seule | 2/30 | 6/30 |
| Inclinaison complète seule | 13/30 | 15/30 |
| Départ complet | 0/30 | 0/30 |

Avec l’altitude seule, les 30 vols SAC finissent en atterrissage dur.
Sur les mêmes départs, PPO finit 22 fois à l’eau et 8 fois hors zone.
Ces mesures concernent les deux checkpoints sélectionnés. Elles motivent
des essais d’entraînement qui diversifient l’altitude et les conditions
horizontales séparément, puis les combinent.

Le modèle SAC avec coût de la graine 1, à 750 000 pas, a été rejoué sur les
mêmes 30 graines. Il obtient 30/30 au palier 0,50, 0/30 en changeant
seulement l’altitude, 3/30 en changeant seulement le décalage et 0/30 en
départ complet. Dans le test de l’altitude, 25 vols finissent en
atterrissage dur et 5 en sortie de zone pour inclinaison excessive.

On a aussi échangé les statistiques de normalisation entre deux
checkpoints de la même graine, sur les départs du jeu de comparaison.
Avec la normalisation du premier checkpoint, le réseau SAC tardif
remonte de 0/20 à 1/20 au palier 0,50. Le réseau PPO tardif remonte
également de 0/20 à 1/20 au palier 0,20. La perte de performance de ces
deux réseaux persiste donc avec les anciennes statistiques à l’évaluation.

### Prolonger le curriculum PPO en commande directe

L’essai de phase 0 utilise notre curriculum `intermediate`, avec une
promotion à 16 poses sur 20 et 20 % de départs du palier précédent.
Le réseau choisit les trois commandes appliquées dans MuJoCo. On compare
les recettes historiques `progress`, avec et sans coût du temps, à deux
essais PPO plus longs. Le premier poursuit la graine 1 de `progress`
avec un coût de 0,05 par décision au-delà de ses 750 000 décisions. Le
second entraîne trois réseaux à partir de poids aléatoires avec le
potentiel `approach` et le même coût du temps. Ce potentiel prend aussi
en compte la vitesse, la rotation et l’inclinaison à proximité du pont.

Les nouveaux essais utilisent quatre simulateurs par réseau. PPO conserve
2 000 transitions par collecte au total, avec dix passes d’optimisation.
La reprise recharge les poids, l’optimiseur, la normalisation et le palier.
Elle relance les simulateurs à partir de la graine d’entraînement.

```powershell
foreach ($seed in 0, 1, 2) {
    uv run --locked python -m rocket_quentin.ppo.train_ppo --phase 0 --seed $seed --steps 1200000 --reward approach --step-cost 0.05 --curriculum intermediate --previous-level-share 0.2 --eval-every 10000 --probe-every 150000 --probe-levels 0.2 0.5 1.0 --num-envs 4 --run-root players/quentin/runs/lpa
}
$historique = Get-ChildItem 'players/quentin/runs/c1128-153602' -Directory -Filter '*-s1-*' | Select-Object -First 1
uv run --locked python -m rocket_quentin.ppo.train_ppo --phase 0 --seed 1 --steps 450000 --resume $historique.FullName --reward progress --step-cost 0.05 --curriculum intermediate --previous-level-share 0.2 --eval-every 10000 --probe-every 50000 --probe-levels 0.2 0.5 1.0 --num-envs 4 --run-root players/quentin/runs/lpr
```

Un essai exploratoire reprend deux idées d’Hugo dans notre simulateur.
Il exprime les écarts et les vitesses horizontales dans le repère de la
fusée et limite les angles de tuyère à ±3°. Le réseau garde le contrôle
des trois commandes et commence avec une exploration plus faible.
Chaque graine (0 et 1) apprend pendant 360 000 décisions avec `approach`,
le même curriculum et deux simulateurs en parallèle. Le script local est
conservé dans `runs/lpcmp/hugo_variant.py`.

Sur chaque recette, les checkpoints sont départagés par les réussites sur
les 20 départs complets de développement, puis par les réussites au palier
0,50 et la précision au centre sur les poses complètes. Les 100 départs
officiels sont évalués après ce choix. Les quatre candidats historiques
(SAC et PPO, avec ou sans coût) ont fait 0/100. Avec le pilote dans la
boucle, nos deux modèles résiduels de phase 0 obtenaient 100/100.

| Recette en commande directe | Budget par graine | Meilleure sauvegarde au palier 0,50 | Meilleure sauvegarde à 80–120 m | Candidat sur le test officiel |
|---|---:|---:|---:|---:|
| SAC `progress` | 750 000 | 19/20 | 1/20 | 0/100 |
| SAC `progress` avec coût | 750 000 | 20/20 | 0/20 | 0/100 |
| PPO `progress` | 750 000 | 6/20 | 0/20 | 0/100 |
| PPO `progress` avec coût | 750 000 | 18/20 | 1/20 | 0/100 |
| PPO repris avec `progress` et coût | 1 200 000 | 20/20 | 0/20 | 2/100 |
| PPO `approach` avec coût | 1 200 000 | 20/20 | 0/20 | 0/100 |
| PPO avec repère de la fusée | 360 000 | 5/20 | 0/20 | 0/100 |

Les colonnes sur 20 résument les maxima sur les graines et les sauvegardes
pour chaque difficulté. Les finaux `approach` donnent 0, 20 et 0 poses
sur 20 au palier 0,50. Les courbes, les résultats par graine et les
références des checkpoints sont conservés dans `runs/lpcmp/`.

La reprise PPO `progress` a terminé à 1 200 000 décisions cumulées.
Sa sauvegarde retenue, à 1 050 000 décisions, réussit 2 départs complets
sur 100 (graines 10043 et 10053). Elle réussissait 0/20 sur le lot complet
de développement. Au palier 0,50, un contrôle dédié utilise
100 autres départs (32600 à 32699). Les sauvegardes choisies pour cette
difficulté obtiennent 100/100 pour SAC avec coût (750 000 décisions),
96/100 pour PPO avec coût (700 000), 98/100 pour la reprise PPO (1 100 000)
et 99/100 pour le meilleur PPO `approach` (1 200 000).

Hugo rapporte aussi des poses en commande directe à difficulté réduite.
Il travaille dans le repère de la fusée et limite la tuyère à ±3°.
Les candidats directs documentés restent à 0/20 sur les départs complets
de développement. Son score de 98/100 par algorithme concerne le RL résiduel.
[Fiche de phase 0 d’Hugo](https://github.com/Hugo-Rodrigues-Dev/rocket-landing-rl/blob/e3a8a102cb21a297e058b2fccfcae959a7e9e26b/players/hugo/comparaisons/phase-0.md#curriculum-3d-sans-pilote)

#### Repartir de poids aléatoires avec PPO

On reprend la recette `progress` avec coût du temps et le curriculum
`intermediate`. Les graines 1, 11 et 21 partent chacune d’un réseau et
d’une normalisation neufs. Le budget est de 1 200 000 décisions par graine,
avec quatre simulateurs par réseau durant toute la collecte. La reprise
historique avait commencé avec un seul simulateur, puis était passée à
quatre après 750 000 décisions.

```powershell
foreach ($seed in 1, 11, 21) {
    uv run --locked python -m rocket_quentin.ppo.train_ppo --phase 0 --seed $seed --steps 1200000 --reward progress --step-cost 0.05 --curriculum intermediate --previous-level-share 0.2 --eval-every 10000 --probe-every 150000 --probe-levels 0.2 0.5 1.0 --num-envs 4 --run-root players/quentin/runs/lpf
}
```

Une variante exploratoire ouvre progressivement la hauteur de départ,
puis élargit l’écart horizontal à hauteur complète. Les paliers suivent
un calendrier fixé à l’avance. À partir de 480 000 décisions, 80 % des
nouveaux épisodes sont tirés dans les conditions complètes du contrat.
Le réseau reçoit des observations dans le repère de la fusée et choisit
les trois commandes, avec une tuyère bornée à ±3°. Les écarts aux vitesses
visées, l’attitude et la rotation interviennent dans la récompense. Les
deux graines apprennent 600 000 décisions. Le script local est dans
`runs/lpcmp/staged_direct.py`.

| Méthode depuis zéro | Graine | Meilleur checkpoint au palier 0,50 | Poses officielles du modèle final | Contacts trop rapides sur le lot officiel |
|---|---:|---:|---:|---:|
| `progress` avec coût | 1 | 0/20 | 0/100 | 0 |
| `progress` avec coût | 11 | 9/20 | 0/100 | 0 |
| `progress` avec coût | 21 | 2/20 | 0/100 | 0 |
| Hauteur puis écart | 41 | 0/20 | 0/100 | 23 |
| Hauteur puis écart | 51 | 0/20 | 0/100 | 68 |

Les candidats choisis sur le lot de développement font aussi 0/100
pour les deux recettes. Le calendrier hauteur puis écart permet à la
graine 51 d’atteindre le pont régulièrement. Sa vitesse verticale moyenne
au premier contact est de 5,13 m/s, au-delà du seuil de 2 m/s pour une
pose dure. Les cinq résultats officiels et les trajectoires d’apprentissage
sont dans `runs/lpcmp/`.

#### PPO direct avec cône d’approche et repère de cap

Ce profil garde la scène et les critères de pose de Quentin. Le réseau
commande la poussée et les deux angles de tuyère à 10 Hz, y compris après
le premier contact. Le cône d’approche définit une vitesse cible qui
favorise le recentrage avant de descendre lorsque la fusée est décalée.
Le score dépend de l’écart à cette vitesse, de la position, de l’attitude,
de la rotation et des contacts. L’effort moteur après le premier contact
coûte des points. Le temps écoulé coûte 100 points et garde son statut de
troncature dans Gymnasium. PPO et la récompense de progression utilisent
un facteur d’actualisation de 0,998 par décision, pour conserver du poids
à la pose à la fin des 30 secondes simulées.

Les observations horizontales sont tournées selon le cap de la fusée.
Le réseau reçoit aussi la hauteur en échelle logarithmique, le temps
restant et l’écart à la vitesse cible. Le départ facile se situe à 2–6 m.
En entraînement, une moitié des épisodes est tirée sur toute la plage
déjà accessible et l’autre sur sa tranche supérieure de largeur 0,1.
La promotion demande 80 poses sur les 100 derniers épisodes de la tranche
haute. Une fois au dernier palier, la moitié des départs est tirée
exactement aux conditions complètes du contrat.

```powershell
foreach ($seed in 31, 41) {
    uv run --locked python -m rocket_quentin.ppo.train_approach train --seed $seed --envs 4 --out "players/quentin/runs/ap0/s$seed"
}
uv run --locked python -m rocket_quentin.ppo.train_approach evaluate 'players/quentin/runs/ap0/s31/best.zip' --split development
```

Les mesures de développement comptent séparément les premiers contacts
à 2 m/s ou moins et les poses complètes. Le checkpoint `best.zip` est
choisi d’abord sur le nombre de poses, puis sur les contacts doux et la
précision. Le dossier de chaque graine garde aussi `final.zip` et les
scores sur les départs complets de développement.

Une variante expérimentale de la graine 31 part aussi de poids aléatoires
avec un écart-type initial d’environ 0,17 par commande au lieu de 0,61.
Les deux courbes sont comparables jusqu’à 819 200 décisions.

```powershell
uv run --locked python -m rocket_quentin.ppo.train_approach train --seed 31 --envs 4 --steps 819200 --initial-log-std -1.8 --out 'players/quentin/runs/ap0/s31-low'
```

Résultats des poids finaux avec les commandes déterministes de PPO.

| Entraînement | Décisions | Poses sur les départs faciles | Poses sur les 100 scénarios du contrat |
| --- | ---: | ---: | ---: |
| Graine 31 | 1 499 136 | 20/20 | 0/100 |
| Graine 41 | 1 499 136 | 20/20 | 0/100 |
| Graine 31, exploration initiale réduite | 819 200 | 0/20 | 0/100 |

Aucun essai n’a quitté le premier palier. Sur le lot facile, les deux
modèles principaux touchent le pont à 0,77 et 0,64 m/s en moyenne.
La variante touche le pont dans les 20 épisodes, chaque fois au-dessus
de la limite de 2 m/s. Sur les départs complets, la graine 31 termine au
temps limite dans les 100 épisodes et la graine 41 sort du domaine de vol
dans les 100 épisodes. Le checkpoint de la graine 41 sélectionné sur les
graines de développement à 1 433 600 décisions obtient trois contacts
doux et aucune pose complète sur les scénarios du contrat.

Pour vérifier le seuil de promotion, les poids finaux des deux modèles
principaux ont été évalués sur les mêmes 100 départs faciles (graines
34 500 à 34 599). Les deux réussissent 100 poses en mode déterministe.
En tirant chaque commande dans la distribution de PPO, comme pendant
la collecte, les taux tombent à 56/100 et 54/100. Ce contrôle mesure
l’effet de l’exploration à poids identiques et éclaire l’écart avec le
seuil de 80 % utilisé pour changer de palier pendant l’entraînement.

#### PPO grouped avec le protocole de Mathis

Cette expérience compare les géométries de Quentin et de Mathis sous
le même protocole de PPO. Le profil `quentin` garde notre fusée, son
centre de masse, sa tuyère et ses jambes en capsules. L'environnement
de Mathis fournit les 26 observations, la récompense, les départs et le
mouvement du pont. Les deux profils décident à 10 Hz avec des sous-pas
MuJoCo de 2 ms. La proximité du pont est mesurée au bout inférieur de
chaque capsule sur notre profil.

Le réseau [grouped de Mathis](../mathis/src/rocket_mathis/networks.py)
sépare les observations en trois groupes. Le **guidage** reçoit la
position, la vitesse, l'écart à la vitesse de référence et l'altitude
logarithmique. L'**attitude** reçoit les axes de la fusée et sa vitesse
angulaire. Le **contexte** reçoit la vitesse du pont, les mesures des
pieds et le temps restant. Chaque groupe passe dans un encodeur
Linear–LayerNorm–SiLU de 64 unités. La fusion produit 256
caractéristiques, suivies d'une couche de 256 unités pour chaque tête
PPO. Le PPO de Mathis partage l'encodeur entre acteur et critique. Le
[spécialiste terminal](src/rocket_quentin/ppo/settling_policy.py) leur
donne chacun leur encodeur et étend le groupe contexte avec les mesures
du pont, de l'appui, du carburant et du moteur, puis du vent en phase 4.
Le champ de vitesse de Mathis est utilisé dans les observations de base.

Le moteur s'éteint après le premier contact physique avec le pont.
Un pied compte pour la pose si sa hauteur au-dessus du pont est
inférieure à 1 cm et si sa projection est dans le pont. Le profil
expérimental termine à 30 s ou à 32 s si un contact permet une
stabilisation. Les mesures comptent les poses après 30 s à part.
Le contrat fixe une troncature à 30 s pour le classement.

Le PPO `grouped` est entraîné sur la barge fixe. Chaque essai demande
1 500 000 décisions avec quatre environnements. Le checkpoint est
sélectionné sur le retour moyen de 20 épisodes de développement, toutes
les 25 000 décisions. Les deux phases sont ensuite évaluées en mode
déterministe sur les graines 10 000 à 10 099. Le module s'appuie sur les
paquets Mathis et `rocket_common` du workspace.

```powershell
uv sync --locked --all-packages
$env:PYTHONUTF8 = '1'
uv run --locked python -m rocket_quentin.ppo.train_grouped train --scene quentin --seed 0 --out players/quentin/runs/grouped/quentin-s0
uv run --locked python -m rocket_quentin.ppo.train_grouped train --scene quentin --seed 1 --out players/quentin/runs/grouped/quentin-s1
uv run --locked python -m rocket_quentin.ppo.train_grouped train --scene mathis --seed 0 --out players/quentin/runs/grouped/mathis-s0
uv run --locked python -m rocket_quentin.ppo.train_grouped evaluate players/mathis/models/ppo-grouped-phase0.zip --scene quentin
```

Résultats sur 100 départs par phase. La distance est la médiane sur
les poses. La vitesse est la moyenne verticale au premier contact.

| Modèle et scène | Passage à difficulté 1 | Checkpoint | Phase 0 (poses, distance, vitesse) | Phase 1 (poses, distance, vitesse) | Poses de phase 1 après 30 s |
| --- | ---: | ---: | --- | --- | ---: |
| Mathis publié sur Mathis | ≈ 316 000 | 1 200 000 | 100/100 · 0,22 m · −0,77 m/s | 99/100 · 0,95 m · −0,64 m/s | 2 |
| Mathis publié sur Quentin | — | 1 200 000 | 100/100 · 0,22 m · −0,77 m/s | 99/100 · 0,95 m · −0,65 m/s | 4 |
| Mathis réentraîné, graine 0 | 315 844 | 1 350 000 | 100/100 · 0,13 m · −0,90 m/s | 100/100 · 0,64 m · −0,67 m/s | 1 |
| Quentin, graine 0 | 360 676 | 1 350 000 | 100/100 · 0,18 m · −0,49 m/s | 100/100 · 0,82 m · −0,47 m/s | 0 |
| Quentin, graine 1 | 297 932 | 1 100 000 | 100/100 · 0,28 m · −0,86 m/s | 97/100 · 0,66 m · −0,77 m/s | 0 |

Les trois réentraînements se terminent à 1 503 232 décisions, après le
dernier lot complet de PPO. Les échecs de phase 1 sont tous des temps
écoulés. À graine 0 et au même nombre de décisions pour le checkpoint,
les deux scènes atteignent le même taux de réussite. Le modèle de
Mathis se pose plus près du centre et celui de Quentin touche le pont
plus doucement. La graine 1 de Quentin montre que le taux sur barge
mobile dépend aussi de l'entraînement.

#### PPO grouped direct sur barge à vagues

L'agent reprend les poids PPO de Quentin graine 0. Le même réseau commande
directement le moteur et les deux axes de tuyère. Trois sorties RCS sont
disponibles en phase 4. Les nouvelles observations décrivent le pont et
l'état au contact. Leur poids augmente entre 10 et 3 m de hauteur mesurée
par rapport au pont. Les vents instantanés sont observés en phase 4.

Les épisodes d'entraînement combinent des départs complets et des états
près du pont enregistrés lors des vols du checkpoint de départ. Le réseau
apprend avec les récompenses et les nouvelles interactions simulées. La
reprise de phase 3 commence par entraîner les connexions des nouvelles
observations de l'acteur. Le critique est entraîné séparément. La phase 4
peut commencer par entraîner les sorties RCS. L'évaluation se fait
depuis les départs complets avec les critères du contrat et la
troncature à 30 s. Le moteur principal est coupé au premier contact.

##### Récompense d'entraînement

Le simulateur commun attribue +100 pour une pose, −100 pour un échec
physique et 0 aux autres décisions. L'entraînement ajoute les termes
suivants.

- −0,05 par décision.
- Près du pont, un coût multiplié par `clip((8 − hauteur) / 7, 0, 1)`.
  Le coût est `18 × désalignement + 3,5 × rotation relative transverse
  + 0,8 × vitesse tangentielle relative + 1,4 × max(0, vitesse de descente relative − 1)`.
  Le désalignement est la norme de la différence entre l'axe de la
  fusée et la normale du pont.
- Au premier contact avec le pont, hors atterrissage dur,
  `12 − min(24, 95 × désalignement + 8 × rotation relative transverse)`.
- Après une pose, jusqu'à +15 selon l'écart au centre du pont. Le bonus
  décroît linéairement à zéro à 7,5 m.
- En cas de temps écoulé, −100 à l'entraînement.

##### Essais en phase 3

La sélection utilise 20 départs de développement (5 100 à 5 119), puis
60 départs complets distincts (5 200 à 5 259). Les essais PPO directs
sur les graines 0, 1 et 2 passent respectivement 33, 34 et 34 départs
sur 60, contre 32 pour le modèle initial. Les deux essais avec repère
du pont donnent 25/60 chacun. La réduction du bruit sur la poussée
donne 33/60. Avec les vagues à 55 % pendant l'entraînement et à pleine
amplitude pendant la mesure, on obtient 34/60. Après poursuite de cet
entraînement à pleine amplitude, les poids finaux donnent 33/60.

Parmi les checkpoints à 34/60, celui de la graine 2 après 65 536
décisions a le plus petit écart médian au centre. Sur les graines du
contrat, il obtient 60/100, un écart médian de 1,00 m et une vitesse de
1,14 m/s au premier contact. Il compte 37 sorties par inclinaison,
2 atterrissages durs et 1 temps écoulé. Le modèle initial obtient 61/100
sur ce lot. Le seuil de 80 % en phase 3 reste à franchir.

```powershell
$env:PYTHONUTF8 = '1'
uv run --locked python -m rocket_quentin.ppo.train_settling evaluate players/quentin/runs/grouped/settling-direct/phase3-s2/best_model.zip --phase 3 --split contract
```

#### Départs terminaux mesurés et apprentissage de la coupure

Le checkpoint Quentin graine 0 a rejoué 256 paires de vols en phase 3
sur les graines 6 000 à 6 255. Chaque paire utilise les mêmes conditions
jusqu'au premier contact. Une exécution force la coupure au premier
contact. L'autre applique la poussée demandée pendant tout le vol.
Le moteur respecte le seuil de poussée de 60 % dans les deux cas.

Chaque vol fournit un état au premier franchissement descendant de 4 m
et un à 2 m avant le contact, hauteur mesurée depuis le pied le plus bas
par rapport au plan instantané du pont. L'écart au centre est mesuré dans
le plan du pont. Les cellules contiennent la médiane puis le 95ᵉ percentile.

| Mesure | Premier passage à 4 m | Premier passage à 2 m | Tous les pas sous 2 m avant le contact |
| --- | ---: | ---: | ---: |
| Rayon autour du centre du pont | 1,69 / 2,86 m | 1,25 / 2,32 m | 1,08 / 2,24 m |
| Désalignement avec la normale du pont | 7,29 / 12,46° | 5,74 / 10,58° | 4,47 / 9,10° |
| Vitesse de descente relative | 4,41 / 5,34 m/s | 2,85 / 3,58 m/s | 1,79 / 3,04 m/s |
| Vitesse latérale relative | 1,81 / 3,24 m/s | 1,36 / 2,32 m/s | 0,84 / 1,90 m/s |
| Vitesse de rotation relative | 0,14 / 0,26 rad/s | 0,11 / 0,21 rad/s | 0,09 / 0,19 rad/s |
| Carburant restant | 49,16 / 55,84 kg | 46,65 / 53,25 kg | 44,14 / 51,39 kg |

La dernière colonne regroupe 3 047 mesures à 10 Hz. Sous 2 m avant
contact, les 90 % centraux des mesures de carburant sont compris entre
34,95 et 51,39 kg.

```powershell
$env:PYTHONUTF8 = '1'
uv run --locked python -m rocket_quentin.ppo.terminal_experiment profile players/quentin/runs/grouped/quentin-s0/best_model.zip --phase 3 --start 6000 --count 256 --jobs 4 --dwell-height 2 --out players/quentin/runs/profil-sous-deux-metres
```

À 2 m, la vitesse latérale médiane est de 1,27 m/s parmi les poses
réussies et de 1,52 m/s parmi les basculements sous coupure automatique.
Les rayons médians sont de 1,29 et 1,18 m respectivement. Ces associations
motivent la mesure des vitesses et de l'attitude en plus de la distance.

Le modèle initial réussit 161/256 vols avec coupure automatique et
168/256 en commande libre. Parmi les 37 paires dont l'issue change,
la commande libre récupère 22 poses et en perd 15. Elle rallume le
moteur après contact au moins une fois dans 132 vols, dont certains
se terminent ensuite en pose. Le moteur est éteint à la fin des 168
poses réussies en commande libre.

La banque contient 512 instantanés. L'entraînement rejoue les états
complets, y compris la position, les vitesses, le mouvement du pont,
le carburant, la poussée précédente et le temps restant. L'échantillonnage
équilibre les deux hauteurs et les issues du pilote d'origine. Le PPO
direct mélange ces états avec 25 % de départs complets. Le spécialiste
apprend sur la banque et reçoit la totalité des commandes au premier
passage sous 4 m avant le contact. Quentin graine 0 assure l'approche
jusqu'à ce relais. Les réseaux apprennent par récompense.

La récompense d'entraînement ajoute un coût borné sous 5 m pour la
dérive, l'attitude et la vitesse, puis un bonus pour un premier contact
aligné et peu rotatif. Une pose rapporte jusqu'à 15 points de précision
et 8 points si le moteur est éteint. La poussée effective après contact
coûte des points lorsqu'au moins deux pieds sont en appui. L'évaluation
reprend les départs complets, les critères de pose du contrat et la
troncature à 30 s.

##### Comparatif court sur 60 nouveaux vols

Chaque essai PPO dure 49 152 décisions. Les graines servent à entraîner
deux politiques indépendantes par configuration. La sélection des poids
utilise les graines 5 100 à 5 119. Le tableau utilise ensuite les
départs complets des graines 5 200 à 5 259.

| Politique | Moteur | Poses graine 0 | Poses graine 1 |
| --- | --- | ---: | ---: |
| Quentin d'origine | Coupure automatique | 32/60 | — |
| Quentin d'origine | Commande libre | 32/60 | — |
| PPO direct, départs complets et états proches du pont | Coupure automatique | 33/60 | 31/60 |
| PPO direct, départs complets et états proches du pont | Commande libre | 34/60 | 36/60 |
| Relais à 4 m | Coupure automatique | 29/60 | 34/60 |
| Relais à 4 m | Commande libre | 36/60 | 33/60 |
| Relais à 4 m, récompense ajustée aux mesures | Commande libre | 36/60 | 37/60 |

Le même spécialiste en commande libre (graine 0, récompense initiale)
donne 33/60 lorsque son relais passe à 2 m. À 4 m, il donne 36/60.
Dans le profil avec coupure automatique, le quart des départs les plus
rapides latéralement à 2 m (au-dessus de 1,78 m/s) donne 24 poses sur 64.
Le quart le plus lent (jusqu'à 0,94 m/s) donne 49 poses sur 64.

La récompense ajustée accentue le coût de la dérive avant et au moment
du contact. La pénalité de vitesse de descente suit une enveloppe de
freinage qui dépend de la hauteur. La commande centrée des spécialistes
partant de zéro sépare la zone moteur éteint de la zone 60–100 % à
l'action zéro. Les forces appliquées respectent les mêmes limites.

##### Relais à 0,8 m et à 2 m sur les phases 3 et 4

Le spécialiste de terminaison part de poids aléatoires et apprend par
PPO sur des instantanés à 0,8 et 0,3 m tirés des graines 6 300 à 6 427.
Quentin graine 0 commande l'approche jusqu'à ce que le pied le plus bas
passe sous 0,8 m du pont. Le spécialiste commande ensuite directement
tous les actionneurs jusqu'à la fin de l'épisode.

Le PPO utilise deux environnements, des rollouts de 512 pas par
environnement, des lots de 256, six époques et `gamma=0.998` à 10 Hz.
Le spécialiste avec coupure automatique (graine 0, taux d'apprentissage
de 0,00030, budget de 98 304 décisions) est sélectionné à 65 536 décisions
et pose 54/60 fois sur un lot indépendant. Le spécialiste à commande
libre repart de ces poids (graine 1, taux de 0,00019, budget de 131 072).
Il est sélectionné à 32 768 décisions et pose 52/60 fois sur le même lot.
La sélection utilise les graines 5 100 à 5 139. Le lot indépendant
utilise les graines 5 200 à 5 259.

Le tableau comparatif utilise les 100 départs complets du contrat, en mode
déterministe. La houle et le vent restent actifs dans tous les essais
de phase 4, y compris lorsque les commandes RCS valent zéro.

| Phase | Politique | Poses | Précision médiane | Vitesse / angle au contact | Carburant | Échecs |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| 3 | Quentin d'origine, coupure automatique | 61/100 | 1,04 m | 1,12 m/s / 1,43° | 41,74 kg | 34 hors zone, 5 durs |
| 3 | Quentin d'origine, libre | 63/100 | 1,02 m | 1,12 m/s / 1,43° | 40,10 kg | 11 hors zone, 16 durs, 3 à l'eau, 7 temps écoulés |
| 3 | Relais, coupure automatique | 84/100 | 0,79 m | 1,09 m/s / 2,53° | 40,80 kg | 14 hors zone, 1 dur, 1 temps écoulé |
| 3 | Relais à 0,8 m, coupure apprise, graine 1 | **90/100** | 0,91 m | 1,07 m/s / 3,56° | 40,03 kg | 8 hors zone, 1 dur, 1 temps écoulé |
| 3 | Relais à 0,8 m, coupure apprise, graine 0 | 88/100 | 0,81 m | 1,11 m/s / 3,11° | 40,51 kg | 11 hors zone, 1 dur |
| 3 | Relais à 2 m, coupure apprise, checkpoint avant apprentissage du RCS | 84/100 | 0,95 m | 1,26 m/s / 3,37° | 40,84 kg | 13 hors zone, 3 durs |
| 4 | Quentin d'origine, coupure automatique, RCS à zéro | 67/100 | 1,05 m | 1,07 m/s / 1,26° | 44,01 kg | 31 hors zone, 1 dur, 1 à l'eau |
| 4 | Quentin d'origine, libre, RCS à zéro | 65/100 | 1,04 m | 1,07 m/s / 1,26° | 42,93 kg | 6 hors zone, 16 durs, 1 à l'eau, 12 temps écoulés |
| 4 | Relais, coupure automatique, RCS à zéro | 86/100 | 0,96 m | 1,04 m/s / 2,36° | 43,35 kg | 13 hors zone, 1 à l'eau |
| 4 | Relais à 0,8 m, coupure apprise, graine 1, RCS à zéro | 88/100 | 1,04 m | 0,98 m/s / 3,53° | 42,51 kg | 11 hors zone, 1 à l'eau |
| 4 | Relais à 0,8 m, coupure apprise, graine 0, RCS à zéro | 90/100 | 0,89 m | 1,09 m/s / 2,97° | 42,94 kg | 9 hors zone, 1 à l'eau |
| 4 | Relais à 2 m, coupure apprise, RCS à zéro | 87/100 | 1,05 m | 1,25 m/s / 3,38° | 43,53 kg | 13 hors zone |
| 4 | Relais à 2 m, coupure apprise, RCS appris | 90/100 | 1,03 m | 1,25 m/s / 3,37° | 43,64 kg | 10 hors zone |
| 4 | Relais à 0,8 m, réentraînement règles de Mathis, RCS à zéro | **91/100** | 0,96 m | 0,93 m/s / 3,24° | 42,84 kg | 7 hors zone, 1 à l'eau, 1 temps écoulé |

Le moteur est éteint à la fin de chaque pose réussie dans ces essais.
Pour les spécialistes à 0,8 m, le relais de graine 1 rallume au moins une
fois sur 53 vols en phase 3 et 52 en phase 4. La graine 0 rallume sur
38 vols en phase 3 et 36 en phase 4. Le relais à 2 m rallume sur 4 et
9 vols, respectivement. Sur les vols avec un premier appui souple, le
temps moteur moyen après cet appui descend à 0,040 s en phase 3 et
0,052 s en phase 4 pour le relais à 2 m.

Pour la phase 4, le modèle distribué est celui à **2 m avec RCS appris**.
Il réalise 90 poses avec 11 vols comportant un rallumage après appui.
Le relais à 0,8 m réglé avec les règles de Mathis réalise une pose de
plus et rallume sur 49 vols. Sur les poses réussies, ce dernier touche
le pont plus doucement (0,94 contre 1,23 m/s de vitesse verticale
relative) et plus près du centre (0,96 contre 1,03 m en médiane).
Le relais à 2 m conserve 0,80 kg de plus en moyenne.

Le relais à 2 m part d'un spécialiste à 0,8 m entraîné en commande
libre. Il apprend ensuite sur des instantanés à 2 et 0,8 m, avec un taux
d'apprentissage de 0,0002. La graine 0 pose 51/60 fois en lot indépendant
après sélection à 131 072 décisions sur un budget de 163 840. La
réplication graine 1 pose 42/60 fois. Les deux graines rallument sur 7
et 3 vols respectivement. Avec RCS appris, le relais à 2 m gagne trois
poses en phase 4 sur le même checkpoint évalué RCS à zéro (90/100
contre 87/100). Il rallume sur 11 vols et coupe sur les 90 poses. Le
checkpoint a été sélectionné à 65 536 décisions pour la graine 1, sur
98 304 décisions avec un taux d'apprentissage de 0,00016. Le transfert
garde les commandes principales du spécialiste et entraîne les
commandes de RCS à partir des instantanés du pont avec vent.

Le meilleur taux de phase 4 provient d'un réentraînement en phase 3
du spécialiste à 0,8 m, avec les règles de Mathis et un coût de
2,5 points par rallumage après contact. Le budget était de 65 536
décisions à 0,00008. La graine 1 a été sélectionnée à 16 384 décisions.
Son score de phase 4 passe de 91/100 à 93/100 avec les règles de
Mathis. Les 91 et 93 poses ont le moteur éteint à la fin. Le modèle
rallume sur 49 vols dans les deux tests. En lot indépendant sous les
règles de Mathis, il pose 57/60 fois en phase 4, dont une pose avec le
moteur encore allumé. Le coût de rallumage n'a pas réduit leur fréquence
de façon régulière d'une graine à l'autre.

À 4 m, le curriculum long pose 33/60 fois en coupure automatique et
30/60 en commande libre. À 20 Hz, les deux essais à 4 m posent 32/60
et 38/60 fois. Avec un relais à 0,8 m, les essais de RCS plafonnent à
83/100 en coupure automatique (86/100 RCS à zéro) et à 88/100 en
commande libre avec ou sans RCS, sur les checkpoints évalués.

Les checkpoints portables contiennent les deux réseaux et les
paramètres de relais. L'option `--landing-rules mathis` conserve le
scénario de Quentin et applique la tolérance de 1 cm aux pieds. Un vol
ayant touché le pont avant 30 s peut alors se poursuivre jusqu'à 32 s.
Les mesures du contrat conservent la limite de 30 s et les contacts
physiques des quatre jambes.

##### Relais à 2 m avec RCS sur les cinq phases

Chaque ligne rejoue le même [checkpoint publié de phase 4](models/ppo-terminal-p4.zip)
et son pilote d'approche intégré sur les 100 graines 10 000 à 10 099.
Les poids, le relais à 2 m et la commande libre du moteur sont les
mêmes sur les cinq phases. On utilise le simulateur de référence,
les critères du contrat écrit et une décision toutes les 0,1 s.

| Phase | Poses | Seuil | Validation | Écart médian au centre | Vitesse verticale / inclinaison moyennes au premier appui | Carburant moyen restant | Échecs |
| --- | ---: | ---: | --- | ---: | ---: | ---: | --- |
| 0 · Barge fixe | 100/100 | 95 % | Validée | 0,36 m | 0,74 m/s / 2,25° | — | Aucun |
| 1 · Barge mobile | 100/100 | 90 % | Validée | 0,74 m | 1,02 m/s / 1,92° | — | Aucun |
| 2 · Carburant | 100/100 | 85 % | Validée | 0,73 m | 1,34 m/s / 1,76° | 44,47 kg | Aucun |
| 3 · Vagues | 84/100 | 80 % | Validée | 0,96 m | 1,26 m/s / 3,37° | 40,84 kg | 13 hors zone, 3 durs |
| 4 · Vent et RCS | 90/100 | 75 % | Validée | 1,03 m | 1,25 m/s / 3,37° | 43,64 kg | 10 hors zone |

Avant la phase 4, les deux entrées de vent valent zéro et seules la
poussée et la tuyère sont transmises au simulateur. En phases 0 et 1,
l'indicateur d'observation du carburant vaut 1 (échelle normalisée)
et la physique n'a pas de réservoir. L'écart au centre et le carburant
sont mesurés sur les poses réussies. Les mesures d'impact utilisent
les vols qui touchent le pont. Le moteur est éteint à la fin de chaque
pose réussie sur les cinq phases.

```powershell
New-Item -ItemType Directory -Force players/quentin/runs | Out-Null
foreach ($phase in 0..4) {
    uv run --locked python -m rocket_quentin.ppo.terminal_experiment evaluate players/quentin/models/ppo-terminal-p4.zip --phase $phase --split contract --landing-rules contract --physics reference --out "players/quentin/runs/terminal-relais-2m-phase-$phase.json"
}
```

##### Reproduire les relais PPO

Depuis la racine du dépôt, installe les paquets et évalue les deux modèles
livrés sur 100 départs complets. L'évaluateur utilise l'action
déterministe des réseaux et produit un résumé et la télémétrie de
chaque vol. L'ablation en phase 4 rejoue le même réseau avec les trois
commandes de couple à zéro. Le vent et les vagues restent actifs.

```powershell
uv sync --locked --all-packages
$env:PYTHONUTF8 = '1'
New-Item -ItemType Directory -Force players/quentin/runs | Out-Null
uv run --locked python -m rocket_quentin.ppo.terminal_experiment evaluate players/quentin/models/ppo-terminal-p3-free.zip --phase 3 --split contract --landing-rules contract --out players/quentin/runs/terminal-p3.json
uv run --locked python -m rocket_quentin.ppo.terminal_experiment evaluate players/quentin/models/ppo-terminal-p4.zip --phase 4 --split contract --landing-rules contract --out players/quentin/runs/terminal-p4.json
uv run --locked python -m rocket_quentin.ppo.terminal_experiment evaluate players/quentin/models/ppo-terminal-p4.zip --phase 4 --split contract --landing-rules contract --no-rcs --out players/quentin/runs/terminal-p4-sans-rcs.json
```

**Collecte des situations de départ.** Le pilote d'approche incorporé
est le checkpoint Quentin graine 0 sélectionné à 1 350 000 décisions
sur la scène Quentin. On le rejoue à 10 Hz en phase 3 sur les graines
6 300 à 6 427 et en phase 4 sur les graines 6 600 à 6 759. On capture
le premier franchissement descendant de 4, 2, 0,8 et 0,3 m, avant tout
contact. La hauteur est celle du pied le plus bas par rapport au plan
du pont. Les instantanés contiennent l'état MuJoCo, les paramètres des
vagues, le vent en phase 4, la poussée, le carburant et le temps écoulé.
Pendant l'entraînement, ces états servent aux resets. La banque
équilibre les hauteurs et les issues observées. PPO choisit les actions
et apprend de leurs conséquences sur de nouvelles trajectoires. La loi
de relais choisit un seul pilote par décision.

**Récompense terminale utilisée pour les deux modèles livrés.** La
pose vaut +100 et l'échec physique ou le temps écoulé −100. Avant le
premier contact, sous 5 m, on pénalise l'inclinaison et la rotation
relatives au pont ainsi que la dérive latérale. La pénalité de vitesse
de descente augmente au-delà de `sqrt(0.65² + 4.5 × hauteur)`. Le
premier contact souple rapporte jusqu'à 12 points selon l'alignement,
la rotation et la vitesse latérale. La pose rapporte jusqu'à 15
points de précision et 8 points si le moteur est alors éteint. Le
temps et la poussée lorsque deux pieds ou plus sont en appui ont un
coût. La commande de poussée apprise réserve les actions négatives à
l'extinction et répartit les actions de 0 à 1 entre 60 % et 100 %
de poussée.

**Campagne d'entraînement.** Les sondes de sélection utilisent les
graines 5 100 à 5 139. On classe par nombre de poses, poses moteur
éteint en commande libre, puis précision. Les graines 5 200 à 5 259
servent à vérifier les checkpoints retenus. Les graines 10 000 à
10 099 sont réservées à l'évaluation finale. Le tableau indique les
étapes utiles à la reproduction des modèles livrés. Les commandes
ci-dessous couvrent aussi les répétitions du relais à 2 m.

| Étape | Phase, graine | Hauteurs des instantanés (m) | Budget → checkpoint | Poses sur 60 |
| --- | --- | --- | --- | ---: |
| Spécialiste initial, coupure automatique | 3, 0 | 0,8 et 0,3 | 98 304 → 65 536 | 54 |
| Affinage de ce spécialiste en commande libre, modèle phase 3 | 3, 1 | 0,8 et 0,3 | 131 072 → 32 768 | 52 |
| Spécialiste initial en commande libre, poids aléatoires | 3, 0 | 0,8 et 0,3 | 98 304 → 98 304 | 33 |
| Affinage du spécialiste libre à 2 m | 3, 0 | 2 et 0,8 | 163 840 → 131 072 | 51 |
| Affinage du spécialiste libre à 2 m | 3, 1 | 2 et 0,8 | 163 840 → 65 536 | 42 |
| Transfert du spécialiste à 2 m, graine 0, puis apprentissage RCS | 4, 0 | 2 et 0,8 | 98 304 → 65 536 | 51 |
| Transfert du spécialiste à 2 m, graine 0, puis apprentissage RCS, modèle phase 4 | 4, 1 | 2 et 0,8 | 98 304 → 65 536 | 54 |

Au dernier palier, les trois commandes de moteur et tuyère du
spécialiste sont reprises de la phase 3 et gelées pour l'entraînement
de phase 4. Les trois nouvelles sorties RCS de l'acteur commencent à
zéro, puis PPO ajuste ces sorties et entraîne le critique. Pendant
l'approche, Quentin graine 0 commande la poussée et la tuyère et les
couples RCS valent zéro. Les runs WandB de cette campagne ont été
enregistrés en mode hors ligne.

```powershell
$root = 'players/quentin/runs/reproduction-ppo-terminal'
New-Item -ItemType Directory -Force $root | Out-Null
$approach = "$root/approche.zip"
uv run --locked python -c "from pathlib import Path; from stable_baselines3 import PPO; Path('$approach').write_bytes(PPO.load('players/quentin/models/ppo-terminal-p3-free.zip', device='cpu').terminal_approach_checkpoint)"

uv run --locked python -m rocket_quentin.ppo.terminal_experiment profile $approach --phase 3 --start 6300 --count 128 --extra-height 0.8 --extra-height 0.3 --out "$root/banque-p3"
uv run --locked python -m rocket_quentin.ppo.terminal_experiment profile $approach --phase 4 --start 6600 --count 160 --extra-height 0.8 --extra-height 0.3 --out "$root/banque-p4"

$common = @('--envs','2','--probe-every','32768','--probe-episodes','40','--approach',$approach,'--approach-share','1','--measured-reward')
$near = @('--phase','3','--bank',"$root/banque-p3/bank.npz",'--bank-height','0.8','--bank-height','0.3','--handover-height','0.8')
uv run --locked python -m rocket_quentin.ppo.train_settling train $approach @common @near --seed 0 --steps 98304 --motor auto --scratch --centered-throttle --warmup 0 --learning-rate 0.0003 --log-std -1.0 --out "$root/p3-auto-08"
uv run --locked python -m rocket_quentin.ppo.train_settling train "$root/p3-auto-08/best_model.zip" @common @near --seed 1 --steps 131072 --motor free --warmup 0 --learning-rate 0.00019 --log-std -1.45 --out "$root/p3-libre-08-g1"
uv run --locked python -m rocket_quentin.ppo.train_settling train $approach @common @near --seed 0 --steps 98304 --motor free --scratch --centered-throttle --warmup 0 --learning-rate 0.0003 --log-std -1.0 --out "$root/p3-initial-libre-08"

foreach ($seed in 0,1) {
    uv run --locked python -m rocket_quentin.ppo.train_settling train "$root/p3-initial-libre-08/best_model.zip" @common --phase 3 --bank "$root/banque-p3/bank.npz" --bank-height 2 --bank-height 0.8 --handover-height 2 --motor free --seed $seed --steps 163840 --warmup 0 --learning-rate 0.0002 --log-std -1.35 --out "$root/p3-libre-2-g$seed"
    uv run --locked python -m rocket_quentin.ppo.train_settling train "$root/p3-libre-2-g0/best_model.zip" @common --phase 4 --bank "$root/banque-p4/bank.npz" --bank-height 2 --bank-height 0.8 --handover-height 2 --motor free --seed $seed --steps 98304 --warmup 98304 --learning-rate 0.00016 --log-std -1.7 --throttle-log-std -2.6 --out "$root/p4-rcs-2-g$seed"
}

uv run --locked python -m rocket_quentin.ppo.terminal_experiment evaluate "$root/p3-libre-08-g1/best_model.zip" --approach $approach --phase 3 --split contract --out "$root/resultat-p3.json"
uv run --locked python -m rocket_quentin.ppo.terminal_experiment evaluate "$root/p4-rcs-2-g1/best_model.zip" --approach $approach --phase 4 --split contract --out "$root/resultat-p4.json"
```

##### Refaire l’entraînement du relais à 2 m avec le contrat v2

Pour le premier agent, repartir du PPO grouped de Mathis en phase 0, sur la
scène Quentin avec les pieds amortis. Le curriculum, la récompense, quatre
environnements CPU, la graine 0, le budget de 1 500 000 décisions et la sélection
toutes les 25 000 décisions reprennent la campagne d’origine.

```powershell
$repro = 'players/quentin/runs/grouped/reproduction-v2-suspension'
New-Item -ItemType Directory -Force $repro | Out-Null
uv run --locked python -m rocket_quentin.ppo.train_grouped train --scene quentin-v2-suspended --seed 0 --steps 1500000 --envs 4 --out "$repro/approach-v2-suspended-s0"
$approach = "$repro/approach-v2-suspended-s0/best_model.zip"
uv run --locked python -m rocket_quentin.ppo.terminal_experiment evaluate $approach --phase 4 --contract-version v2 --physics suspended --split contract --motor free --out "$repro/approche-p4.json"
```

Si le premier agent en commande libre obtient au moins 99 poses sur 100 en
phase 4, la campagne s’arrête ici. Sinon, analyser les issues du rapport par vol
et refaire les deux banques d’états avec le premier agent nouvellement entraîné.
Dans les commandes de profilage et d’entraînement terminal ci-dessus, passer
`--contract-v2-suspension`. Garder les graines 6300–6427 et 6600–6759 pour la
collecte et les graines 5100–5139 pour la sélection. Reprendre le spécialiste
libre initial à 0,8 m (graine 0, 98 304 décisions), son affinage à 2 m
(graine 0, 163 840 décisions), puis le transfert avec RCS
(graine 1, 98 304 décisions). Utiliser `--eval-batch-size 1` pour retrouver
le mode de sélection historique. Le RCS reste à zéro aux deux premiers stades et
est appris au dernier, comme dans la campagne d’origine. Pour l’évaluation
finale du relais, passer `--contract-version v2 --physics suspended --motor free`.

La campagne complète a retenu le premier agent à 1 300 000 décisions.
En phase 4, il obtient 60 poses sur les 100 départs officiels en commande libre
et 66 avec coupure automatique. Les deux modes comptent 30 atterrissages durs.
Dans la banque indépendante de phase 4, les 57 vols ratés en commande libre ont
tous franchi les 2 m avant le contact. Le seuil d’arrêt a déclenché la
spécialisation. Les checkpoints ont été sélectionnés à 98 304, 131 072 et
32 768 décisions pour les trois étapes terminales, sur les sondes de développement.

| Politique sur le contrat v2, pieds amortis | Phase 0 | Phase 1 | Phase 2 | Phase 3 | Phase 4 | Lot indépendant phase 4 |
|---|---:|---:|---:|---:|---:|---:|
| Relais à 2 m avec le premier agent d’origine | 100/100 | 100/100 | 100/100 | 98/100 | 97/100 | 57/60 |
| Relais à 2 m réentraîné | 100/100 | 100/100 | 96/100 | 93/100 | 90/100 | 58/60 |

En phase 4 officielle, le nouveau relais gagne 30 poses par rapport à son
premier agent, dont 34 départs récupérés et 4 poses perdues. Parmi les 10
échecs, 3 se terminent à l’eau, 3 par un atterrissage dur, 3 hors zone et
1 par un crash. Le relais a été passé sur les 100 vols. Les 90 poses se font
moteur coupé, avec 1,815 m d’écart médian au centre et 11,72 kg de carburant
restant en moyenne. Le relais avec le premier agent d’origine obtient 0,978 m et
15,57 kg. Les deux relais
restent distincts et les données de l’expérience sont dans
`runs/grouped/reproduction-v2-suspension/`.

##### Apprendre le RCS dès le début du vol

Cette expérience réentraîne le premier agent d’origine du relais à 2 m.
Le réseau conserve les 26 observations de PPO grouped et les poids
des trois sorties de poussée et de tuyère. Les trois nouvelles sorties de couple
RCS commencent à zéro. PPO affine ensuite tout le réseau en commande libre sur
des vols complets de phase 2, avec le contrat v2 et les pieds amortis.
La récompense reprend le potentiel de guidage grouped, avec un coût de 1 par kg
consommé et un bonus de 8 à la pose moteur éteint.

```powershell
$vol = 'players/quentin/runs/full-flight-rcs-v2'
New-Item -ItemType Directory -Force $vol | Out-Null
uv run --locked --all-packages python -m rocket_quentin.ppo.train_full_flight_rcs players/quentin/models/ppo-terminal-p4.zip --out "$vol/p2-s0-1300k" --steps 1300000 --envs 8 --seed 0
$agent = "$vol/p2-s0-1300k/best_model.zip"
foreach ($phase in 2..4) {
    uv run --locked --all-packages python -m rocket_quentin.ppo.terminal_experiment evaluate $agent `
        --phase $phase --contract-version v2 --physics suspended --motor free --split contract `
        --batch-size 20 --out "$vol/agent-p$phase.json"
}
```

Le checkpoint est choisi uniquement sur les graines 5400–5439 de phase 2.
On compare aussi les poids de fin d’entraînement sur les trois phases, et on
mesure l’effet du RCS en rejouant le même checkpoint avec `--no-rcs`.
L’option `--approach $agent` permet de reprendre le spécialiste d’origine
à 2 m avec le premier agent réentraîné.

La campagne W&B a terminé 1 302 528 décisions sur huit processus CPU.
Le checkpoint classé premier en développement a été sauvegardé à 131 072 décisions.
Chaque évaluation ci-dessous utilise les 100 graines 10000 à 10099.

| Premier agent joué seul | Phase 2 | Phase 3 | Phase 4 |
|---|---:|---:|---:|
| Checkpoint retenu en développement | 97/100 | 93/100 | 92/100 |
| Checkpoint à 1 302 528 décisions | 98/100 | 86/100 | 88/100 |

En phase 4, les commandes RCS du checkpoint retenu valent en moyenne
4,2 %, 3,0 % et 3,8 % des couples maximaux, en valeur absolue. Neutraliser
les trois commandes conserve 92 poses sur 100. Deux départs changent de
réussite vers échec et deux changent dans l’autre sens. Avec le spécialiste
d’origine à 2 m, le premier agent ayant appris le RCS atteint 96/100,
contre 97/100 pour le relais avec le premier agent d’origine. Les poids intermédiaires et finaux
sont rattachés au [run d’entraînement W&B](https://forge.coreweave.com/wandb/quentin-bouchot-cpe-lyon-formation-continue/rocket-landing-rl/runs/zanr29or).

##### Accélérer la simulation et les évaluations

Deux optimisations de la branche de Mathis ont été adaptées au
simulateur de Quentin. Le produit vectoriel de la poussée passe par
MuJoCo et les contacts sont lus par identifiants avec un index
précalculé des jambes. Les vitesses du pont et l'angle d'impact sont
calculés aux sous-pas qui en ont besoin. La méthode conserve la
simulation sous-pas par sous-pas, le calcul du carburant et les
critères du contrat.

Les sondes PPO terminales et l'évaluation sur le lot indépendant
jouent par défaut jusqu'à 20 vols en lot. À chaque décision, les
observations sont regroupées par pilote avant son appel. Chaque
fusée passe le relais à sa propre hauteur et garde sa propre
simulation. L'option `--eval-batch-size 1` rétablit les sondes
séquentielles pour la reproduction des anciennes campagnes.

Sur les 40 graines de développement en phase 4, le rejeu du modèle à
2 m prend 31,5 s avant optimisation, 20,5 s après optimisation avec un
vol à la fois, puis 17,0 s par lots de 20. Les 40 issues restent les
mêmes. Sur les 100 graines du contrat, le lot de 20 donne les mêmes
90 poses que le rejeu séquentiel, avec une précision médiane de 1,04 m
contre 1,03 m. Les calculs neuronaux par lots peuvent modifier les
arrondis et les trajectoires. Le rejeu séquentiel des 100 graines a
reproduit les trajectoires enregistrées. Il reste le mode par défaut
pour le contrat. `--batch-size 20` active le mode en lot dans
l'évaluateur terminal.

Un réentraînement de contrôle en phase 4, sur 4 096 décisions, deux
environnements et deux sondes de 20 vols, est passé de 57,7 s à
40,8 s sur ce PC. Cette mesure inclut les sondes et la sauvegarde du
checkpoint.

Le portage des actionneurs et des sous-pas groupés de Mathis demanderait
une validation physique à part, en particulier pour la barge, les
vagues, le vent et la masse variable. Son `jump start` fait jouer le
début des épisodes d'entraînement par un contrôleur PD, avec une
passation qui monte progressivement. Notre curriculum démarre sur des
états enregistrés avec le PPO d'approche et garde le relais en
évaluation. Les deux méthodes s'appliquent à des objectifs différents.

## Apprentissage par renforcement avec SAC

Le parcours actif entraîne SAC à partir de poids aléatoires. L’agent choisit ses actions, observe leurs conséquences dans Gymnasium et apprend à partir des récompenses. Le curriculum adapte la difficulté des départs aux performances mesurées sur des graines de développement. Les graines du contrat sont réservées au test final.

- `src/rocket_quentin/common/` contient le simulateur des phases 0 à 4, la scène MuJoCo, le rendu et les fonctions de récompense.
- `src/rocket_quentin/sac/` contient l’entraînement par renforcement. Les runs locaux et leurs checkpoints sont enregistrés dans `runs/sac/`.
- `src/rocket_quentin/pilot/` contient le pilote de référence utilisé pour les comparaisons et le RL résiduel.

Depuis la racine du dépôt, cette commande reproduit l’essai de phase 4, avec les vagues, le vent et le RCS actifs dès le premier palier. La récompense `approach` ajoute un signal de progression vers le pont et de stabilité à proximité du contact.

```powershell
foreach ($trainingSeed in 0, 1, 2) {
    uv run --locked python -m rocket_quentin.sac.train_sac --phase 4 --steps 48000 --reward approach --curriculum flight --eval-every 4000 --previous-level-share 0.15 --probe-every 16000 --probe-levels 1 --seed $trainingSeed
}
```

Voir les [commandes d’évaluation SAC](models/sac/README.md) pour tester un checkpoint.

### Comparer le curriculum à des départs de difficulté fixe

En phase 0, on entraîne trois graines au niveau `0.50` et trois aux départs
complets `1.00`. Chaque essai garde les réglages SAC, la récompense `progress`
et le budget des essais historiques avec curriculum. Les checkpoints sont
comparés toutes les 50 000 décisions sur les mêmes graines de développement.

```powershell
foreach ($level in '0.50', '1.00') {
    foreach ($seed in 0, 1, 2) {
        uv run --locked python -m rocket_quentin.sac.train_sac --phase 0 --seed $seed --steps 750000 --reward progress --fixed-difficulty $level --eval-every 10000 --probe-every 50000 --probe-levels 0.2 0.5 1.0
    }
}
```

Les six essais sont allés jusqu’au bout. Les checkpoints ont obtenu 0/20
aux trois difficultés de comparaison, et les journaux ne comptent aucune
pose réussie pendant l’entraînement. Le lot SAC avec curriculum a appris
des poses à difficulté intermédiaire. La comparaison renseigne donc sur
l’acquisition initiale du comportement. L’étude de sa conservation aurait
nécessité que les essais à difficulté fixe apprennent eux aussi à se poser.

### Résultats de l’essai SAC en phase 4

| Graine d’entraînement | Premier palier, jeu de promotion | Premier palier, jeu de comparaison | Départs complets, jeu de comparaison |
|---|---:|---:|---:|
| 0 | 6/20 | 10/20 | 0/20 |
| 1 | 4/20 | 0/20 | 0/20 |
| 2 | 15/20 | 17/20 | 0/20 |

Scores à 48 000 pas. Le curriculum utilise les graines 5000 à 5019 pour
les promotions. Aucun run n’a atteint le seuil de 16/20 sur ce jeu pendant
l’entraînement. Les mesures de comparaison utilisent les graines 5100 à 5119.
Les trois checkpoints sont conservés localement dans `runs/sac/`. Les graines
officielles restent réservées à un candidat qui réussit les départs complets.

## Simulateur et comparaisons par phase

### Phase 4 avec vent et RCS

`RocketLandingEnv(phase=4)` ajoute un vent horizontal moyen tiré entre
0 et 8 m/s et un vecteur de rafale corrélé dans le temps, de norme bornée
à 3 m/s. La traînée est appliquée au centre de masse, à l'opposé de la
vitesse de la fusée par rapport à l'air. Le réseau observe les deux
composantes du vent actuel.

Les actions contiennent les trois commandes du moteur principal suivies
des trois commandes du RCS. Les axes transverses x et y de la fusée
permettent d'appliquer jusqu'à ±1 000 N·m. L'axe longitudinal z permet
jusqu'à ±100 N·m. Le RCS fonctionne aussi lorsque le moteur principal
est coupé. Le contrat ne spécifie pas sa consommation et les 80 kg
modélisés alimentent le moteur principal.

Le pilote de référence utilise le vent mesuré pour corriger sa
trajectoire latérale. Il utilise le RCS pour amortir les rotations et
s’aligner avec le pont à l’approche du contact.

```powershell
uv run --locked python -m rocket_quentin.common.demo_episode --phase 4 --mode pilot --seed 12
uv run --locked python -m rocket_quentin.evaluate --phase 4 --development-level 1
```

Dans la démo 3D, les mesures du vent et de la barge s'affichent à gauche.
Les mesures de la fusée, du moteur et du RCS s'affichent à droite.
La flamme s'oriente avec la tuyère et s'allonge avec la poussée effective.
Appuie sur `R` pour rejouer le départ.

### Phase 3 avec vagues

Le pont de `RocketLandingEnv(phase=3)` se déplace toujours horizontalement.
Il oscille aussi de ±0,5 m en hauteur, sur une période de 8 s, et de ±3°
en roulis et tangage, avec deux périodes tirées entre 6 et 10 s. Les
trois oscillations démarrent à des phases tirées à chaque épisode.
Les glissières et les charnières transmettent le mouvement du pont aux
contacts dans MuJoCo. Les efforts qui maintiennent la trajectoire
prescrite compensent notamment le poids de la barge.

On mesure la hauteur des jambes au-dessus du plan incliné du pont.
Lorsqu'une jambe touche, le test d'atterrissage dur utilise la vitesse
verticale relative à ce point du pont, qui varie avec sa translation et
sa rotation. L'observation ajoute la normale du pont, sa vitesse de
rotation et sa vitesse verticale actuelles aux mesures de phase 2.

Le pilote de référence vise la normale du pont sous 1,5 m, tient
compte de sa vitesse de rotation et ralentit au toucher.

```powershell
uv run --locked python -m rocket_quentin.evaluate --phase 3 --development-level 1
```

### Phase 2 avec carburant

`RocketLandingEnv(phase=2)` garde la barge mobile et ajoute 80 kg de
carburant. La masse passe de 1 080 kg à 1 000 kg à mesure que le réservoir
se vide. On conserve le centre de masse et on ajuste l'inertie
proportionnellement à la masse. La consommation suit la poussée effective
`T / (300 × g)`. Le moteur s'éteint sous 60 % de la poussée maximale ou
quand le réservoir se vide, y compris au milieu d'un pas physique.
L'observation ajoute le carburant restant en kilogrammes avant les quatre
indicateurs de contact.

Le pilote de référence combine la vitesse verticale observée, la hauteur et
la masse de la fusée pour choisir quand allumer le moteur.

```powershell
uv run --locked python -m rocket_quentin.evaluate --phase 2 --development-level 1
```

### Phase 1 sur barge mobile

`RocketLandingEnv(phase=1)` démarre avec la barge au repos. Toutes les
0,05 s, on tire sa vitesse visée à partir d'un processus d'Ornstein-Uhlenbeck
(θ = 0,5, σ = 1), puis on borne sa norme à 3 m/s. Le pont rejoint cette
vitesse avec une accélération horizontale d'au plus 0,5 m/s². Ses glissières
MuJoCo donnent au pont une vitesse connue du solveur de contacts. La fusée
peut ainsi être entraînée par frottement.

L'observation de phase 1 comporte 21 valeurs. La position horizontale et
la vitesse de la fusée sont exprimées par rapport au pont. Deux composantes
de vitesse actuelle de la barge s'ajoutent juste avant les quatre contacts.
La condition de pose utilise aussi la vitesse relative au pont. Les trois
commandes restent la poussée et les deux angles de tuyère. Voir la
[fiche MDP](../../docs/mdp-etape-1.pdf) et le [contrat](../../CONTRACT.md).

Depuis la racine du dépôt, ces commandes ouvrent la scène animée et évaluent
le pilote sur les 20 départs de développement complets.

```powershell
uv run --locked python -m rocket_quentin.common.demo_episode --phase 1 --mode pilot --seed 12
uv run --locked python -m rocket_quentin.evaluate --phase 1 --development-level 1
```

Le pilote de référence obtient 20/20, avec un écart médian de 0,59 m au centre.

## Essais SAC historiques en phase 0

### Entraîner SAC avec le curriculum

Depuis la racine du dépôt, lance les deux versions de la récompense avec
les mêmes graines d'entraînement et le même budget.

```powershell
foreach ($rewardMode in @("sparse", "progress")) {
    foreach ($trainingSeed in 0, 1) {
        uv run --locked python -m rocket_quentin.sac.train_sac --reward $rewardMode --steps 6000 --eval-every 1000 --seed $trainingSeed
    }
}
```

Au niveau 0, la fusée part de 4 à 9 cm au-dessus du pont, près du centre et
presque droite. SAC contrôle les trois actions dès le départ. Tous les 1 000
pas dans cet exemple, le script évalue la politique sans exploration sur
20 graines de développement.
À partir de 16 réussites sur 20, il augmente la difficulté de 0,1 pour les
prochains départs. Au niveau 1, les départs suivent le contrat complet.

Chaque run enregistre sa configuration, ses résultats par niveau, le modèle
et les statistiques de normalisation dans `players/quentin/runs/`. W&B
enregistre le run hors ligne par défaut.

- `sparse` utilise les récompenses de base. Atterrissage réussi +100, échec
  physique −100, vol et limite de temps 0.
- `progress` ajoute `0,995 × potentiel_après − potentiel_avant`. Le potentiel
  vaut `−10 × (h/(h+1) + d/(d+2))`, avec `h` la hauteur au-dessus du pont,
  ramenée à zéro si elle devient négative, et `d` la distance horizontale à
  son centre, en mètres. Le potentiel final vaut zéro pour une fin physique.
  À la limite de temps, on garde le potentiel du dernier état.

Pour comparer un modèle sur les niveaux 0, 0,1 et 0,2, ajoute
`--development` à la commande d'évaluation. Les graines 5100 à 5119 sont
distinctes de celles qui décident les promotions.

Comparaison après 6 000 décisions par run. Chaque cellule donne le nombre
d'atterrissages sur les mêmes 20 départs de comparaison.

| Récompense | Graine d'entraînement | Difficulté 0 | Difficulté 0,1 | Difficulté 0,2 |
|---|---:|---:|---:|---:|
| `sparse` | 0 | 15/20 | 11/20 | 0/20 |
| `progress` | 0 | 20/20 | 18/20 | 3/20 |
| `sparse` | 1 | 7/20 | 9/20 | 0/20 |
| `progress` | 1 | 14/20 | 13/20 | 4/20 |

Les rapports `comparison.json` sont dans les dossiers des quatre runs.

Premiers essais à 6 000 décisions par graine, sur les graines d'entraînement 0
et 1. Le départ initial à 30–65 cm a donné 0 réussite sur 20 pour les
deux runs. Avec le départ à 4–9 cm, la graine 0 a atteint 17/20 au niveau
0 après 2 000 décisions, puis 10/20 au niveau 0,1 à la fin. La graine 1 a
terminé à 9/20 au niveau 0. Ces mesures utilisent les départs de développement.

### Comparer le palier intermédiaire à 0,15

Les deux curricula utilisent la récompense `progress`. Le curriculum
`standard` passe de 0,1 à 0,2. Le curriculum `intermediate` ajoute 0,15
entre les deux. Le seuil de promotion reste 16 poses sur 20.

```powershell
foreach ($curriculumMode in @("standard", "intermediate")) {
    foreach ($trainingSeed in 0, 1, 2) {
        uv run --locked python -m rocket_quentin.sac.train_sac --reward progress --curriculum $curriculumMode --steps 20000 --eval-every 1000 --seed $trainingSeed
    }
}
```

Pour comparer les modèles au palier 0,2, rejoue les mêmes 20 départs de
développement pour chaque dossier de run. Le rapport compte notamment
les atterrissages durs et les sorties avec une inclinaison supérieure à 60°.

```powershell
uv run --locked python -m rocket_quentin.evaluate --development-level 0.2 --run-dir "players/quentin/runs/sac/p0-progress-intermediate-s0-EXEMPLE"
```

Résultats après 20 000 décisions d'entraînement par run, sur les graines
d'évaluation 5100 à 5119 au palier 0,2.

| Graine d'entraînement | Poses standard | Poses avec 0,15 | Sorties par inclinaison standard | Sorties par inclinaison avec 0,15 |
|---:|---:|---:|---:|---:|
| 0 | 1/20 | 20/20 | 9 | 0 |
| 1 | 14/20 | 10/20 | 1 | 6 |
| 2 | 4/20 | 4/20 | 7 | 6 |
| Total | 19/60 | 34/60 | 17 | 12 |

Aucun atterrissage dur dans les six évaluations finales à 0,2. Le gain
global vient de la graine 0. Le palier 0,15 n'améliore pas toutes les graines.
Les rapports détaillés sont dans `comparison-level-0.2.json` dans chaque run.

### Isoler la difficulté liée à l'altitude

Pour cette expérience, `--altitude-only` augmente seulement la hauteur de
départ. Les autres variables restent tirées dans leurs plages du palier 0.
On garde SAC, la récompense `progress`, le curriculum `intermediate` et
20 000 décisions par graine, comme dans le comparatif précédent.

```powershell
foreach ($trainingSeed in 0, 1, 2) {
    uv run --locked python -m rocket_quentin.sac.train_sac --reward progress --curriculum intermediate --altitude-only --probe-every 4000 --steps 20000 --eval-every 1000 --seed $trainingSeed
}
```

Tous les 4 000 pas, le même modèle est évalué aux paliers 0,2 et 0,3, sur les
graines 5100 à 5119. Les résultats de `fixed-levels.json` servent au suivi.
Les promotions restent décidées sur les graines 5000 à 5019. Chaque
checkpoint contient le modèle et les statistiques de normalisation associées.

Pour rejouer un checkpoint à 0,3, ajoute `--altitude-only` pour isoler la
hauteur. Sans ce drapeau, le test fait aussi varier les autres conditions de
départ comme dans le curriculum précédent.

```powershell
uv run --locked python -m rocket_quentin.evaluate --development-level 0.3 --altitude-only --run-dir "players/quentin/runs/sac/p0-progress-intermediate-altitude-s0-EXEMPLE/checkpoints/step-08000"
```

Résultats des modèles entraînés en faisant varier uniquement l'altitude, après
20 000 décisions. Chaque colonne utilise les mêmes 20 graines par modèle.

| Graine | Altitude seule à 0,2 | Altitude seule à 0,3 | Paramètres combinés à 0,2 | Paramètres combinés à 0,3 |
|---:|---:|---:|---:|---:|
| 0 | 2/20 | 0/20 | 1/20 | 0/20 |
| 1 | 10/20 | 3/20 | 10/20 | 3/20 |
| 2 | 4/20 | 3/20 | 4/20 | 3/20 |
| Total | 16/60 | 6/60 | 15/60 | 6/60 |

Les trois modèles du comparatif précédent, entraînés en augmentant tous les
paramètres, obtenaient 34/60 à 0,2 sur les départs combinés. Au palier 0,3,
ils obtiennent 5/60 sur chacun des deux types de départ. Dans l'expérience
altitude seule, la graine 2 passe de 12/20 à 0,2 à 12 000 décisions à 4/20
à la fin, sur les mêmes départs de comparaison.

Les rapports `comparison-combined.json` et `comparison-altitude-experiment.json`
contiennent les résultats détaillés des nouveaux runs et des runs de référence.

### Garder des départs du palier précédent

Le paramètre `--previous-level-share 0.25` donne à chaque nouvel épisode
après une promotion 25 % de chances de partir au palier précédent et 75 %
de partir au nouveau. La valeur `0` utilise seulement le palier courant.
La promotion continue à dépendre de 16 réussites sur 20 au palier courant.

```powershell
foreach ($previousShare in @("0", "0.25")) {
    foreach ($trainingSeed in 0, 1, 2) {
        uv run --locked python -m rocket_quentin.sac.train_sac --reward progress --curriculum intermediate --previous-level-share $previousShare --probe-every 4000 --steps 20000 --eval-every 1000 --seed $trainingSeed
    }
}
```

Chaque checkpoint mesure séparément les paliers courant et précédent, ainsi
que les niveaux fixes 0,2 et 0,3, sur les mêmes 20 départs de comparaison par
niveau. Aucun mélange n'est appliqué pendant ces tests. Les résultats sont
dans `fixed-levels.json` et les checkpoints dans `checkpoints/`.

Résultats après 20 000 décisions, sur les graines de comparaison 5100 à 5119.

| Graine | Palier 0,2 sans mélange | Palier 0,2 avec 25 % | Palier 0,3 sans mélange | Palier 0,3 avec 25 % |
|---:|---:|---:|---:|---:|
| 0 | 20/20 | 10/20 | 1/20 | 1/20 |
| 1 | 10/20 | 12/20 | 1/20 | 0/20 |
| 2 | 4/20 | 10/20 | 3/20 | 3/20 |
| Total | 34/60 | 32/60 | 5/60 | 4/60 |

Avec le mélange et la graine 0, le score au palier précédent 0,15 passe
de 18/20 à 12 000 décisions à 5/20 à 16 000 décisions, puis 10/20 à la fin.
Ces trois mesures utilisent les mêmes départs.

### Compter les réussites réellement collectées pendant l'entraînement

Chaque run enregistre maintenant `training-outcomes.json`. À chaque intervalle
d'évaluation, ce fichier compte les issues des épisodes d'entraînement
terminés dans l'intervalle, ventilées par difficulté effectivement tirée au
départ de chaque épisode. Il attribue les décisions d'un épisode à
l'intervalle où cet épisode se termine. Les décisions des épisodes en cours
ne sont donc pas comptées dans les totaux par issue. Le fichier indique aussi
la taille du buffer SAC, le coefficient d'entropie et sa cible.

La température SAC est réglée comme dans les valeurs par défaut de
Stable-Baselines3 2.9.2. `ent_coef="auto"` part de 1 et s'ajuste pendant
l'apprentissage. `target_entropy="auto"` vaut −3 ici, car la fusée a trois
commandes continues. Les autres réglages sont dans `config.json`.

Trois répétitions du curriculum mélangé, à 20 000 décisions, ont reproduit
les scores d'évaluation précédents avec la télémétrie activée. Réussites
parmi les épisodes réellement terminés pendant l'entraînement :

| Graine | Palier 0 | Palier 0,1 | Palier 0,15 | Palier 0,2 | Palier 0,3 | Coefficient d'entropie final |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 11/38 | 0/2 | 8/17 | 12/34 | — | 0,0264 |
| 1 | 35/64 | 51/51 | 32/68 | 21/50 | 0/2 | 0,0791 |
| 2 | 83/166 | 34/47 | — | — | — | 0,0563 |

Pour la graine 0, entre 12 000 et 16 000 décisions, SAC a réussi 4 des
6 épisodes terminés partis du palier 0,15 et 2 des 12 partis de 0,2.
Pendant cette fenêtre, son score déterministe sur les départs de
comparaison à 0,15 est descendu de 18/20 à 5/20.

### Entraîner plus longtemps avec un plafond à 0,2

L'option `--max-difficulty 0.2` conserve les paliers intermédiaires jusqu'à
0,2 et empêche toute promotion au-delà. On garde la récompense `progress`
et 25 % de départs au palier précédent. Le budget est de 32 000 décisions
par graine.

```powershell
foreach ($trainingSeed in 0, 1, 2) {
    uv run --locked python -m rocket_quentin.sac.train_sac --reward progress --curriculum intermediate --previous-level-share 0.25 --max-difficulty 0.2 --probe-levels 0.15 0.2 --probe-every 4000 --steps 32000 --eval-every 1000 --seed $trainingSeed
}
```

Sur les départs fixes de comparaison à 0,2, le critère choisi pour cette
expérience est d'obtenir au moins 16 poses sur 20 à trois checkpoints
consécutifs. On suit en parallèle les poses à 0,15 pour mesurer la
conservation des performances au palier précédent.

Résultats sur les mêmes 20 graines de comparaison par palier à chaque
checkpoint. Les colonnes des 20 000 à 32 000 décisions portent sur le
palier 0,2.

| Graine | Arrivée à 0,2 | 20 000 | 24 000 | 28 000 | 32 000 | Palier 0,15 à 32 000 |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 8 000 | 9/20 | 14/20 | 11/20 | 20/20 | 20/20 |
| 1 | 7 000 | 12/20 | 20/20 | 12/20 | 20/20 | 20/20 |
| 2 | 22 000 | 12/20 | 12/20 | 11/20 | 10/20 | 12/20 |

Les trois graines ont atteint 0,2. Elles y ont réussi respectivement
57/98, 90/127 et 23/41 épisodes d'entraînement terminés. Le score de
comparaison passe de 33/60 à 20 000 décisions à 50/60 à 32 000. Aucun
run ne réussit 16/20 à trois checkpoints consécutifs. L'expérience mesure
l'évolution dans les runs plafonnés. Elle ne comporte pas de run sans
plafond au même budget de 32 000 décisions.

### Évaluer sur les départs du contrat

Pour mesurer le pilote de référence ou un modèle sauvegardé sur les 100
graines officielles, utilise les commandes ci-dessous. Remplace le dossier
d'exemple par le chemin affiché au début de ton run.

```powershell
uv run --locked python -m rocket_quentin.evaluate
uv run --locked python -m rocket_quentin.evaluate --run-dir "players/quentin/runs/sac/p0-progress-standard-s0-EXEMPLE"
```

### Essayer un épisode Gymnasium

Depuis la racine du dépôt, colle ce bloc dans PowerShell. La commande
`[-1, 0, 0]` coupe le moteur et garde la tuyère dans l'axe.

```powershell
@'
from rocket_quentin.common.env import RocketLandingEnv

env = RocketLandingEnv()
observation, info = env.reset(seed=12)
print(f"Altitude de départ : {observation[2]:.1f} m")
while True:
    observation, reward, terminated, truncated, info = env.step([-1, 0, 0])
    if terminated or truncated:
        print(f"Fin après {env.data.time:.2f} s : {info}, récompense {reward:+g}")
        break
env.close()
'@ | uv run --locked python -
```

Les trois valeurs de l'action vont de −1 à +1. La première règle la poussée
de 0 à 19 620 N. Les deux autres règlent chacune un angle de −10° à +10°.
Une commande reste active pendant dix pas MuJoCo de 5 ms, sauf si l'épisode
se termine plus tôt.

L'observation contient 19 valeurs dans cet ordre :

- position horizontale par rapport à la barge, puis hauteur du pied le plus bas au-dessus du pont ;
- vitesse linéaire et vitesse angulaire, chacune sur trois axes ;
- directions des axes x et z de la fusée, exprimées dans le repère monde ;
- quatre indicateurs de contact avec le dessus du pont.

La première récompense est simple : +100 à l'atterrissage, −100 en cas
d'échec physique, 0 en vol et à la limite de temps.

### Voir la scène et la poussée

Pour voir **le même épisode Gymnasium** en 3D, avec la graine 12 et le moteur
coupé, lance cette commande depuis la racine du dépôt :

```powershell
uv run --locked python -m rocket_quentin.common.demo_episode
```

La caméra suit la descente et la fenêtre reste ouverte sur la dernière image.
Appuie sur `R` dans la fenêtre pour rejouer le même départ, ou ajoute
`--seed 13` à la commande pour essayer un autre départ.

### Comparer le pilote vertical au moteur coupé

Ces deux commandes partent du même scénario de développement. La fusée est
droite, à 100 m au-dessus du centre du pont, et descend à 10 m/s.

```powershell
uv run --locked python -m rocket_quentin.common.demo_episode --mode vertical
uv run --locked python -m rocket_quentin.common.demo_episode --mode vertical-freefall
```

Le pilote vise une vitesse de descente de plus en plus faible à l'approche du
pont. Si la fusée descend trop vite, il augmente la poussée. Il coupe le moteur
au premier contact. La flamme indique la direction et l'intensité de la poussée. À la fin, PowerShell
affiche la vitesse au contact pour comparer les deux essais.

### Comparer le redressement de la fusée

Ces deux essais démarrent au-dessus du centre à 100 m avec la même inclinaison
de 5°. Les deux utilisent le freinage vertical. Dans le premier, un correcteur
PD oriente aussi la tuyère pour redresser la fusée. Il corrige l'inclinaison
et freine la rotation pour éviter de dépasser la verticale.

```powershell
uv run --locked python -m rocket_quentin.common.demo_episode --mode attitude
uv run --locked python -m rocket_quentin.common.demo_episode --mode attitude-uncorrected
```

### Comparer le guidage vers le centre du pont

Les deux essais partent à 100 m d'altitude, à environ 14,4 m du centre,
avec une vitesse horizontale de 1 m/s qui éloigne la fusée du pont.
Le pilote latéral incline la fusée pour corriger le décalage et la vitesse.
Le pilote précédent stabilise seulement l'orientation et la descente.

```powershell
uv run --locked python -m rocket_quentin.common.demo_episode --mode lateral
uv run --locked python -m rocket_quentin.common.demo_episode --mode lateral-uncorrected
```

Pour rejouer un départ aléatoire de la phase 0 avec le pilote complet :

```powershell
uv run --locked python -m rocket_quentin.common.demo_episode --mode pilot --seed 12
```

### Voir la scène et tester le moteur

Depuis la racine du dépôt, ouvre la scène MuJoCo de la phase 0 :

```powershell
uv run --locked python -m mujoco.viewer --mjcf=players/quentin/src/rocket_quentin/common/assets/scene.xml
```

La fusée démarre à 15 cm du pont pour observer la gravité et les contacts. Ce départ
sert à tester la scène. Les départs du contrat seront générés à chaque épisode par
l'environnement Gymnasium.

Pour voir la poussée en action, lance la démo interactive :

```powershell
uv run --locked python -m rocket_quentin.common.demo_thrust
```

Dans la fenêtre, appuie sur `1` pour couper le moteur, `2` pour le vol
stationnaire, `3` pour la pleine poussée ou `4` pour incliner la tuyère.
Chaque touche relance un essai de 1,4 seconde. La flamme sous la tuyère
indique la direction de la poussée, et sa longueur représente l'intensité.

Pour vérifier la poussée et les limites de la tuyère :

```powershell
uv run --locked pytest players/quentin/tests/test_thrust.py -v
```

Dans la simulation, `apply_thrust` prend une force en newtons et deux angles en
degrés. On l'appelle avant chaque pas de physique. Les deux angles à zéro
orientent la poussée suivant l'axe de la fusée. Droite et au repos, la fusée
reste à la même hauteur avec une poussée de 9 810 N, qui compense son poids.

```bash
# entraînement :
# évaluation (graines 10 000 à 10 099) :
```

## Notes

Choix de conception, essais, ce qui a marché ou pas.
