# Comment nous avons entraîné l’agent d’atterrissage

Le comparatif principal oppose le **pilote seul**, **SAC résiduel** et
**PPO résiduel**. Pour chaque algorithme, on compare le modèle de phase 0
à un modèle entraîné directement en phase 4. Les essais en commande
directe restent dans l’historique. [Commandes et résultats](README.md#comparatif-des-agents-résiduels)

## Pourquoi l’expérience résiduelle relève du RL

On reprend le protocole d’Hugo sur la barge fixe de Quentin. À chaque décision,
le pilote de Quentin calcule une commande de base à partir des mesures de notre
simulateur. Le réseau propose une correction sur chacune des trois commandes.
On multiplie ces corrections par `0.12`, `0.22` et `0.22`, puis on les ajoute
à la commande du pilote et on sature le tout dans `[−1, 1]`. Quand le pilote
commande une coupure moteur, sa commande est appliquée telle quelle. Cette
composition est utilisée pendant l’entraînement et pendant l’évaluation.

**La cible d’apprentissage est le retour obtenu dans le simulateur.** Stable-Baselines3
appelle `model.learn()` sur les trajectoires produites avec les corrections du
réseau. PPO met à jour sa politique à partir des avantages estimés sur ses vols.
SAC réutilise les transitions dans son tampon et estime la valeur des actions.
Le pilote produit une partie de l’action appliquée. Ses commandes ne servent
jamais de réponses à imiter et les scripts ne chargent aucune démonstration.
Le réseau peut découvrir des corrections différentes selon leurs effets sur
la trajectoire. [Article de Johannink et al.](https://arxiv.org/abs/1812.03201)

Les poids publiés par Hugo sont d’abord rejoués **sans mise à jour** pour mesurer
leur transfert sur notre scène et notre pilote. Les nouveaux essais PPO et SAC
partent ensuite des initialisations standard de Stable-Baselines3 et apprennent
8 192 décisions chacun. On choisit une graine sur les 20 départs de développement
avant l’évaluation des 100 départs officiels. Le témoin utilise le pilote avec
une correction exactement nulle. Les scores de ce protocole concernent le
système **pilote + réseau** pendant le vol. [Protocole et résultats](README.md#reproduire-le-rl-résiduel-dhugo)

Les modèles retenus ont enregistré 80 passages d’optimisation PPO
(16 collectes de 512 décisions, cinq époques par collecte) et 1 792 mises
à jour SAC (une toutes les quatre décisions après la collecte initiale).
Les paramètres diffèrent des snapshots à zéro décision. Sur les mêmes
20 départs de développement, la distance médiane du candidat PPO passe
de 0,235 m à 0,187 m et celle du candidat SAC de 0,235 m à 0,202 m.
Les deux candidats réussissent déjà 20/20 avant apprentissage avec le
pilote actif. Ces mesures rendent visible l’effet de l’entraînement sur
la correction, avec un taux de pose déjà au plafond.

En phase 4, on applique le même principe avec six corrections. Les trois
sorties supplémentaires concernent le RCS. Les modèles partent de poids
aléatoires et apprennent sur les départs de phase 4, avec vent, vagues et
carburant limité. Les deux algorithmes partagent la récompense, les mêmes
budgets de décisions et les mêmes règles de sélection. [Protocole de phase 4](README.md#entraîner-sac-et-ppo-résiduels-directement-en-phase-4)

## Essais SAC en commande directe

**SAC**, pour *Soft Actor-Critic*, est une méthode d’apprentissage par renforcement. L’acteur choisit des actions et les critiques estiment leur intérêt à partir des récompenses observées. L’objectif de l’acteur combine la récompense attendue avec un terme d’entropie qui favorise la diversité des actions pendant l’entraînement. [Article original de Haarnoja et al.](https://proceedings.mlr.press/v80/haarnoja18b.html)

SAC apprend par récompense. Dans nos essais avec curriculum, le réseau
commence près du pont et la difficulté augmente quand il réussit
suffisamment de poses. Les paramètres et les comparaisons par graine sont
décrits dans le [README](README.md#essais-sac-historiques-en-phase-0).

Les essais avec curriculum utilisent deux couches de 64 neurones, un taux
d’apprentissage de 0,0003, des lots de 128, un tampon de 100 000 transitions
et un facteur d’actualisation de 0,995.
[Réglages SAC](src/rocket_quentin/sac/train_sac.py)

## Récompense en commande directe

La récompense de base du simulateur vaut +100 pour une pose, −100 pour
un échec physique et 0 en vol ou à la limite de temps. La variante
`progress` ajoute le terme `0,995 × potentiel suivant − potentiel courant`.
Le potentiel dépend de la hauteur et de l’écart horizontal. Une variante
de l’expérience déduit aussi 0,05 à chaque décision pendant l’entraînement.
[Code des récompenses](src/rocket_quentin/common/reward.py)

Les graines 10 000 à 10 099 restent réservées à l’évaluation officielle.
[Contrat commun](../../CONTRACT.md)
