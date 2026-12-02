# Modèle de référence de Quentin

Le relais à **2 m** combine deux politiques **PPO grouped** en commande directe. Il valide les cinq phases du contrat v2 avec pieds amortis, dont **96 poses sur 100 en phase 4**. Le ZIP contient les poids des deux agents. [Checkpoint dans le dépôt](models/ppo-terminal-p4-rcs-approach.zip) · [Checkpoint sur W&B](https://forge.coreweave.com/wandb/quentin-bouchot-cpe-lyon-formation-continue/rocket-landing-rl/artifacts/model/ppo-terminal-p4-rcs-approach/v0)

## Comment fonctionne PPO

PPO (*Proximal Policy Optimization*) est un algorithme acteur-critique d’apprentissage par renforcement. L’acteur choisit les actions et le critique estime la récompense future attendue. Pendant l’entraînement, l’acteur échantillonne des actions dans le simulateur. À partir des récompenses et des estimations du critique, PPO calcule un avantage pour chaque action. Un avantage positif indique qu’elle a fait mieux que la valeur attendue.

PPO réutilise chaque lot de trajectoires pendant plusieurs époques d’optimisation. Son objectif écrêté limite le gain que l’acteur peut tirer d’une variation trop forte du rapport entre les probabilités d’une action avant et après la mise à jour. Il collecte ensuite de nouvelles trajectoires avec la politique mise à jour. Au rejeu, la politique gaussienne utilise son action moyenne. [Article de Schulman et al.](https://arxiv.org/abs/1707.06347)

## Comment fonctionne le relais

1. **Approche.** Le premier PPO pilote depuis le départ. Il reprend les poids du PPO grouped de Quentin graine 0, ajoute trois sorties RCS initialement neutres, puis affine tout le réseau en vol complet en phase 2, sous le contrat v2 avec pieds amortis.
2. **Passage de relais.** Quand le pied le plus bas entre dans la zone entre le plan instantané du pont et **2 m**, avant tout contact, le spécialiste prend les commandes jusqu’à la fin du vol. Les deux politiques pilotent à **10 Hz**.
3. **Pose.** Le spécialiste part d’instantanés collectés en vol dans le simulateur, à **2 m et 0,8 m** pour son dernier affinage. Les instantanés servent à initialiser le simulateur. PPO choisit ensuite ses propres actions et apprend de leurs conséquences. Au dernier affinage en phase 4 historique, les commandes moteur et tuyère reprises du spécialiste de phase 3 sont gelées, pendant que les sorties RCS et le critique apprennent. La référence actuelle conserve ce spécialiste et l’évalue avec les pieds amortis.

Chaque politique produit six commandes normalisées pour la poussée, les deux axes de la tuyère et les trois couples RCS. Le RCS est disponible à partir de la phase 2. Le moteur est en commande libre, y compris au contact. [Approche](src/rocket_quentin/ppo/train_full_flight_rcs.py) · [Spécialiste](src/rocket_quentin/ppo/train_settling.py) · [Règle de relais](src/rocket_quentin/ppo/terminal_experiment.py)

**Grouped** désigne l’architecture du réseau. Les observations sont réparties en trois groupes, guidage, attitude et contexte. Chaque groupe passe dans un encodeur linéaire de 64 unités avec LayerNorm et SiLU. La concaténation est projetée vers 256 caractéristiques. L’acteur et le critique ont chacun une couche cachée de 256 unités avec Tanh. L’approche utilise **26 observations** et partage l’encodeur entre acteur et critique. Le spécialiste utilise **43 observations**, avec davantage d’informations proches du pont, et un encodeur distinct pour chacun. [Encodeur de l’approche](../mathis/src/rocket_mathis/networks.py) · [Encodeur du spécialiste](src/rocket_quentin/ppo/settling_policy.py)

## Hyperparamètres et influence

**Faible**, **Moyenne**, **Forte** et **Inconnue** indiquent l’ampleur de l’effet dans les essais rapides. **Inconnue** signifie que les départs ou les graines testés donnent des indications insuffisantes ou contradictoires. Les valeurs sont celles des deux politiques livrées. Les réglages d’optimisation sont évalués après réentraînement et les réglages de vol par rejeu à poids fixes. Le classement évalue l’ampleur de l’effet, dans les deux sens.

### Optimisation PPO

| Hyperparamètre | Approche | Spécialiste | Rôle | Influence approche / spécialiste |
|---|---:|---:|---|---|
| `learning_rate` | 0,00010 | 0,00016 | Amplitude des mises à jour de l’optimiseur Adam. | Faible / Faible |
| `n_steps` | 1 024 | 512 | Décisions collectées par environnement avant une mise à jour. | Moyenne / Faible |
| `n_envs` | 8 | 2 | Environnements parallèles, soit des lots de collecte de 8 192 et 1 024 décisions. À `n_steps` fixe, ce réglage change aussi la taille du lot. | Faible / Faible |
| `batch_size` | 256 | 256 | Nombre de transitions dans un mini-lot d’optimisation. | Faible / Faible |
| `n_epochs` | 10 | 6 | Nombre maximal de passes sur chaque lot collecté. | Faible / Faible |
| `gamma` | 0,998 | 0,998 | Facteur d’actualisation qui définit le poids des récompenses futures. | Faible / Faible |
| `gae_lambda` | 0,95 | 0,95 | Pondère les erreurs temporelles successives dans l’estimation de l’avantage. | Faible / Faible |
| `clip_range` | 0,20 | 0,15 | Marge du rapport de probabilités dans l’objectif écrêté de l’acteur. | Faible / Faible |
| `ent_coef` | 0,005 | 0,0005 | Poids du bonus d’entropie, qui encourage la diversité des actions à l’entraînement. | Faible / Faible |
| `vf_coef` | 0,5 | 0,5 | Poids de l’erreur du critique dans la perte totale. | Faible / Faible |
| `max_grad_norm` | 0,5 | 0,5 | Limite la norme du gradient avant la mise à jour. | Faible / Faible |
| `normalize_advantage` | Oui | Oui | Centre et normalise les avantages dans les mini-lots. | Faible / Faible |
| `target_kl` | Désactivé | 0,015 | Seuil de divergence KL utilisé par SB3 pour interrompre une optimisation qui modifie trop la politique. | Moyenne / Faible |
| `clip_range_vf` | Désactivé | Désactivé | Option d’écrêtage des changements de prédiction du critique. | Moyenne / Faible |
| `use_sde` | Non | Non | Option de bruit d’exploration dépendant de l’état. Le réglage actuel utilise une politique gaussienne standard. | Faible / Faible |
| Adam β₁ | 0,9 | 0,9 | Lissage de la moyenne du gradient. | Faible / Faible |
| Adam β₂ | 0,999 | 0,999 | Lissage de la moyenne du gradient au carré. | Faible / Faible |
| Adam ε | 10⁻⁵ | 10⁻⁵ | Stabilise le dénominateur de la mise à jour. | Faible / Faible |
| Adam weight decay | 0 | 0 | Coefficient de pénalisation des poids. | Inconnue / Moyenne |


### Architecture, collecte et sélection

| Réglage | Approche | Spécialiste | Rôle | Influence |
|---|---|---|---|---|
| Largeur des encodeurs de groupe | 64 | 64 | Capacité de chaque branche du réseau. | Faible |
| Largeur de la fusion | 256 | 256 | Taille du vecteur qui combine les trois groupes. | Faible |
| Largeur des têtes | 256 | 256 | Capacité des têtes de l’acteur et du critique. | Faible |
| Encodeur partagé | Oui | Non | Permet à l’acteur et au critique d’apprendre une représentation commune. | Moyenne |
| Écart-type initial hors poussée | Logarithme −2,3 pour le RCS, tuyère reprise des poids source | Logarithme −1,7 pour la tuyère et le RCS | Règle l’exploration initiale des commandes angulaires. | Faible / Faible |
| Écart-type initial de la poussée | Repris des poids source | Logarithme −2,6 | Règle l’exploration initiale sur la poussée du spécialiste. | Faible |
| Phase d’apprentissage | Phase 2, vols complets, pieds amortis | Phase 4 historique, départs terminaux | Détermine les conditions rencontrées pendant l’apprentissage. | Faible / Faible |
| Banque de départs | Vol complet | 456 états à 2 m ou 0,8 m | Détermine les situations sur lesquelles le spécialiste apprend. | Faible |
| Durée du gel de l’acteur | 0 décision | 98 304 décisions | Maintient fixes les commandes principales pendant le transfert RCS du spécialiste. | Faible |
| Graine d’entraînement | 0 | 1 | Fixe les tirages de la collecte et de l’optimisation. | Moyenne |
| Budget et checkpoint retenu | 1 300 000 demandées, 1 302 528 exécutées, poids retenus à 131 072 décisions | 98 304 exécutées, poids retenus à 65 536 décisions | Borne l’entraînement. Le checkpoint est choisi en développement. | Forte |
| Fréquence des sondes | Toutes les 65 536 décisions | Toutes les 32 768 décisions | Détermine les checkpoints candidats au classement. | Forte |
| Taille du lot de développement | 40, graines 5 400 à 5 439 | 40, graines 5 100 à 5 139 | Fixe les départs servant au choix du modèle. | Faible |
| Taille du lot au rejeu | 20 vols | 20 vols | Regroupe les prédictions afin d’accélérer l’évaluation. | Faible |

Les réglages d’architecture et la graine ont été évalués sur l’approche. Pour l’architecture, le transfert initial conserve les prédictions. L’essai gSDE rapproche l’amplitude initiale du bruit de celle du modèle de base avant la collecte. L’influence du budget et de la fréquence des sondes vient de l’historique de l’agent d’approche. La taille des sondes compare le classement sur 40 départs à celui sur chaque moitié de 20. La sélection classe les checkpoints par poses, poses moteur coupé, puis précision.

### Récompense et commande de vol

| Réglage | Valeur | Rôle | Influence |
|---|---|---|---|
| Potentiel d’approche | w_vel = 1 | Pondère l’écart à la vitesse de guidage. | Faible |
| Potentiel d’approche | w_pos = 0,2 | Pondère l’écart de position. | Faible |
| Potentiel d’approche | w_tilt = 10 | Pondère l’inclinaison. | Faible |
| Potentiel d’approche | w_omega = 5 | Pondère la rotation. | Faible |
| Potentiel d’approche | w_feet = 2,5 | Pondère les pieds en appui. | Faible |
| Actualisation du potentiel | 0,998 | Pondère le potentiel du nouvel état dans la récompense d’approche. | Faible |
| Coût de carburant de l’approche | 1 point par kg | Pénalise la consommation à chaque décision. | Faible |
| Pose / échec de l’approche | +100 / −100 | Récompense l’issue du vol. | Faible / Faible |
| Précision / moteur coupé, approche | Jusqu’à +50 / +8 | Encourage une pose centrée et moteur coupé. | Faible / Faible |
| Impact dur de l’approche | −50 au seuil, −10 par m/s supplémentaire, plancher −100 | Pénalise la sévérité d’un impact dur. | Faible / Faible pour la base et la pente |
| Pose et échec du spécialiste | +100 et −100 | Récompense l’issue du vol. | Faible |
| Coût de temps du spécialiste | 0,05 par décision à 10 Hz | Encourage une pose rapide. | Faible |
| Récompense de guidage du spécialiste | Activée sous 5 m avant contact | Pénalise l’excès de vitesse, la dérive et le désalignement avant le contact. | Faible |
| Premier contact souple du spécialiste | Jusqu’à +12 | Récompense un premier appui aligné et peu rotatif. | Faible |
| Précision / moteur coupé, spécialiste | Jusqu’à +15 / +8 | Encourage une pose centrée et moteur coupé. | Faible / Faible |
| Effort moteur en appui / coût de rallumage | 2,0 / 0 | Pondère la poussée en appui et l’événement de rallumage. | Faible / Faible |
| Hauteur de relais | 2 m | Détermine quand le spécialiste prend le contrôle. | Moyenne |
| Fréquence de commande | 10 Hz pour les deux politiques | Détermine combien de temps une action reste appliquée. | Moyenne |
| Poussée recentrée | Activée pour le spécialiste | Une action de poussée négative commande l’extinction. À partir de la phase 2, les actions de 0 à 1 couvrent 60 à 100 % de poussée. | Moyenne |
| Coupure automatique | Désactivée | Laisse la politique choisir quand éteindre et rallumer le moteur. | Faible |
| RCS | Disponible à partir de la phase 2 | Permet de commander l’attitude, y compris moteur éteint. | Faible |

Les essais d’apprentissage utilisent **8 192 décisions et deux graines** par variante, soit une collecte PPO pour l’approche et huit pour le spécialiste avec les réglages de référence. Le relais est ensuite rejoué en phase 4 sur 32 départs appariés par graine. Les réglages de vol sont rejoués sur 64 départs avec le ZIP final. Les seuils Moyen / Fort sont de 6,25 / 12,5 points de réussite, 0,10 / 0,25 m de précision, 0,10 / 0,25 m/s au contact ou 1 / 3 kg de carburant. Pour les essais à deux graines, le seuil doit être atteint dans le même sens sur les deux lots. Ces niveaux décrivent les variations testées sur ce budget court. Les graines officielles restent réservées à l’évaluation finale.

[Essais et résultats sur W&B](https://forge.coreweave.com/wandb/quentin-bouchot-cpe-lyon-formation-continue/rocket-landing-rl/runs/quentin-sensibilite-relais-2m) · [Transfert de l’approche](README.md#apprendre-le-rcs-dès-le-début-du-vol) · [Récompense du spécialiste](src/rocket_quentin/ppo/terminal_env.py) · [Configuration du guidage](../mathis/src/rocket_mathis/config.py)

## Résultats phase par phase

Le ZIP final a été rejoué en mode déterministe sur 100 départs officiels par phase, graines **10 000 à 10 099**, avec le contrat v2, les pieds amortis et le moteur en commande libre. La fenêtre normale est de 30 s, avec jusqu’à 2 s supplémentaires si un pied a déjà touché le pont. La pose exige quatre pieds en contact, une vitesse relative au pont inférieure à 0,2 m/s et une vitesse angulaire relative inférieure à 0,1 rad/s. [Contrat commun](../../CONTRACT.md#fin-dépisode) · [Vérification des contacts](src/rocket_quentin/ppo/contract_v2_env.py)

| Phase | Seuil | Poses | Écart médian au centre | Vitesse verticale au contact | Inclinaison au contact | Carburant restant | Allumages | Échecs |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| 0 · Barge fixe | 95 % | **100/100** | 0,49 m | 1,41 m/s | 3,09° | — | — | 0 |
| 1 · Barge mobile | 90 % | **100/100** | 0,69 m | 1,19 m/s | 2,56° | — | — | 0 |
| 2 · Carburant et RCS | 85 % | **100/100** | 0,88 m | 1,17 m/s | 2,11° | 13,10 kg | 8,95 | 0 |
| 3 · Vagues | 80 % | **95/100** | 0,83 m | 1,22 m/s | 2,63° | 11,37 kg | 10,07 | 2 impacts durs, 3 hors zone |
| 4 · Vent | 75 % | **96/100** | 1,14 m | 1,30 m/s | 2,58° | 12,51 kg | 12,39 | 1 impact dur, 3 hors zone |

La précision, le carburant et les allumages sont calculés sur les poses réussies. Les mesures de premier contact incluent les vols qui ont touché le pont. La vitesse verticale est exprimée positivement en descente. Le moteur est éteint à la fin de chacune des **491 poses**, et le spécialiste prend la main sur les **500 vols**.

[Commande de rejeu](README.md#relais-à-2-m-de-référence) · [Résultats W&B](https://forge.coreweave.com/wandb/quentin-bouchot-cpe-lyon-formation-continue/rocket-landing-rl/runs/quentin-reference-2m-rcs) · [Entraînement de l’approche sur W&B](https://forge.coreweave.com/wandb/quentin-bouchot-cpe-lyon-formation-continue/rocket-landing-rl/runs/zanr29or)
