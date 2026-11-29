# Phase 1 — barge mobile

## Ce qui change

- La géométrie du pont est fixée à un corps avec deux glissières horizontales. Sa vitesse est
  présente dans MuJoCo, y compris pendant la résolution du contact et du frottement.
- Une cible de vitesse est tirée toutes les 50 ms avec un processus d'Ornstein–Uhlenbeck
  (`θ = 0,5 s⁻¹`, `σ = 1 m/s/√s`). La cible est bornée à **3 m/s** et le pont la suit avec
  une accélération bornée à **0,5 m/s²**. La barge démarre immobile au centre.
- La position, la vitesse et les critères de contact sont relatifs au pont. Les observations
  passent de 19 à 21 valeurs, avec les deux composantes de vitesse de la barge. Les trois
  commandes de la fusée restent les mêmes. La cible future du pont ne fait pas partie des observations.

## Protocole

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

## Évaluation officielle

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

## Reprise du PPO autonome de phase 0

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

## Reproduire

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

### Essais autonomes

Le PPO repris avec un taux de 0,00003 atteint **18/20** au meilleur contrôle
de développement à 80–120 m. Le meilleur modèle de la reprise évalué sur le
lot officiel obtient **75/100**, avec 99 contacts et 12 fins par limite de temps.
Le seuil de la phase est de **90/100**.

TD3 autonome, graine 0, cumule **0 pose et 16 contacts sur 20 au palier 0**
après 16 384 décisions. Son premier contrôle à 80–120 m donne 0 pose sur 20.
