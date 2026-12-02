# Hugo — Rocket Landing RL

Une fusée apprend à se poser sur une barge dans un environnement Gymnasium et MuJoCo. Le [contrat commun](../../CONTRACT.md) fixe le scénario, les seuils et le protocole d’évaluation.

## Démarrer

Depuis la racine du dépôt `rocket-landing-rl`, installer les dépendances puis rejouer le PPO de phase 0. Enlever `--headless` pour ouvrir le simulateur.

```powershell
uv sync --all-packages --locked
& .\players\hugo\run.ps1 demo_3d --headless --mode learned --phase 0 --algo ppo --control direct --direct-level 7 --seed 10000 --model players/hugo/models/phase0-ppo-direct.zip
& .\players\hugo\run.ps1 train_direct --phase 0 --algo ppo --braking --official --model players/hugo/models/phase0-ppo-direct.zip
```

## Résultats à présenter

Les scores ci-dessous sont mesurés sur les 100 graines du contrat, de 10 000 à 10 099.

| Phase | Politique | Poses sur 100 | Précision médiane | Vitesse verticale au contact | État |
|---|---|---:|---:|---:|---|
| 0 · Barge fixe | PPO direct | **98** | 1,555 m | −0,415 m/s | Seuil de 95 atteint. [Modèle](models/phase0-ppo-direct.zip) |
| 0 · Barge fixe | SAC direct | **95** | 2,474 m | −1,178 m/s | Seuil de 95 atteint par le checkpoint local `validated.zip`. |
| 0 · Barge fixe | PPO / SAC résiduels | **98 / 98** | 0,273 / 0,492 m | −1,353 / −1,269 m/s | Pilote seul à 97 poses. [Comparaison](docs/EXPERIENCES.md#phase-0) |
| 1 · Barge mobile | PPO direct | **87** | 2,046 m | −0,633 m/s | Sous le seuil de 90. Meilleur contrôle de nuit conservé. |
| 1 · Barge mobile | TRPO direct | **78** | — | — | Sous le seuil de 90. Meilleur contrôle de nuit conservé. |
| 2 · Carburant | PPO direct | **63** | — | — | Essai historique à 80 kg sans RCS. [Écarts au contrat v2](docs/EXPERIENCES.md#ce-que-les-scores-permettent-de-comparer) |

Les analyses, réglages et commandes détaillées sont regroupés dans [Expériences et reproduction](docs/EXPERIENCES.md). Pour l’oral et le rapport, commencer par [PPO et SAC sur barge fixe](docs/EXPERIENCES.md#phase-0), [le passage à la barge mobile](docs/EXPERIENCES.md#phase-1) et le [bilan d’équipe](docs/EXPERIENCES.md#bilan-equipe).

## Où trouver le code

| Partie | Emplacement |
|---|---|
| Réglages des agents | [PPO](src/rocket_hugo/ppo/), [SAC](src/rocket_hugo/sac/), [TD3](src/rocket_hugo/td3/), [TQC et TRPO](src/rocket_hugo/contrib/) |
| Curriculum, entraînement et évaluation | [training/](src/rocket_hugo/training/) |
| Environnement et pilote de référence | [simulation/](src/rocket_hugo/simulation/), [phases 3 et 4 — vagues et vent](src/rocket_hugo/simulation/phase3_4_env.py), [pilot/](src/rocket_hugo/pilot/) |
| Visualisation et rejeu | [demos/](src/rocket_hugo/demos/) |
| Modèles publiés | [models/](models/) |

## Résultats locaux et W&B

[Rapport des résultats de Hugo](https://forge.coreweave.com/wandb/quentin-bouchot-cpe-lyon-formation-continue/rocket-landing-rl/reports/Hugo-R-sultats-des-agents-en-commande-directe--VmlldzoxODM5NTkxMw)

L’import des entraînements directs relit les rapports locaux de Hugo. Les runs sont regroupés sous `hugo` dans le [projet d’équipe](https://forge.coreweave.com/wandb/quentin-bouchot-cpe-lyon-formation-continue/rocket-landing-rl/table). Dans les graphiques, `decisions` donne le nombre de décisions cumulées. Les mesures du curriculum, du développement et de l’évaluation officielle ont chacune leur série.

```powershell
& .\players\hugo\run.ps1 import_wandb
& .\players\hugo\run.ps1 import_wandb --publish
```

La première commande affiche les données retenues depuis `players/hugo/runs/`. Les campagnes historiques doivent être présentes sur le poste. La publication requiert la connexion W&B du poste.
Après une campagne PPO, ajoute `--campaign $root --publish` pour publier ses rapports.

Pour chercher un run, y compris dans les archives locales, depuis la racine du dépôt :

```powershell
python players/hugo/src/rocket_hugo/training/list_runs.py --algo sac
```

Les anciens tests de lancement non référencés sont regroupés dans `runs/_archives/diagnostics/`. Les configurations, journaux et checkpoints y restent consultables.
