# Atterrissage de fusée sur une barge

Projet IA & RL · Hugo Rodrigues, Mathis Lambert et Quentin Bouchot · 2 décembre 2026

**Objectif.** Entraîner un agent à poser une fusée sur quatre pieds dans un simulateur 3D Gymnasium/MuJoCo. La difficulté augmente avec le déplacement de la barge, le carburant limité, les vagues et le vent. [Contrat](../../CONTRACT.md)

## Résultats par phase

Poses sur 100 départs d’évaluation par phase, en mode déterministe (graines 10 000 à 10 099).

| Phase                 | Seuil | Hugo · commande directe           | Mathis · PPO grouped                                             | Quentin · relais PPO à 2 m |
| --------------------- | ----: | ---------------------------------- | ----------------------------------------------------------------- | ---------------------------- |
| 0 · Barge fixe       |    95 | **98 PPO**, **95 SAC** | **100**                                                     | **100**                |
| 1 · Barge mobile     |    90 | 87 PPO, 78 TRPO                    | **99** avec le modèle de phase 0                           | **100**                |
| 2 · Carburant et RCS |    85 | 63 PPO, scène historique à 80 kg | **98** avec pieds amortis | **100** avec pieds amortis |
| 3 · Vagues           |    80 | 13 et 13 PPO, pieds rigides | **91**, même PPO de phase 2 | **98** avec pieds amortis |
| 4 · Vent             |    75 | 15 et 16 PPO, pieds rigides | — | **97** avec pieds amortis |

### Ce que les scores permettent de comparer

Hugo a intégré le réservoir de 50 kg, le RCS dès la phase 2 et les pieds amortis de Mathis. Le tableau conserve les scores Hugo des campagnes précédentes. Les nouveaux scores restent à mesurer après reprise du PPO. Chez Quentin, le relais associe deux PPO avec passage au spécialiste à 2 m. [Mathis](https://github.com/Hugo-Rodrigues-Dev/rocket-landing-rl/blob/bfffb97/players/mathis/README.md) · [Quentin](../quentin/README.md#contrat-v2-avec-pieds-amortis)

## Progression des algorithmes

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

[Essais et configurations de Hugo](comparaisons/README.md) · [Graphique apparié de phase 0](docs/comparaison-appariee-phase-0.png) · [Campagnes de Mathis](https://github.com/Hugo-Rodrigues-Dev/rocket-landing-rl/blob/bfffb97/players/mathis/README.md) · [Expériences de Quentin](../quentin/README.md)

## Sujet CPE et objectif « Excellent »

| Critère                    | Priorité avant le rendu                                                                                                                       |
| --------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------- |
| **Environnement**     | Livrer une démo et un rejeu reproductible selon le contrat v2. Montrer les tests des contacts, du carburant et des perturbations.             |
| **Réseau**           | Répéter MLP contre grouped avec les mêmes budgets et plusieurs graines. Rapporter précision, vitesse au contact et temps d’apprentissage. |
| **Algorithmes**       | Comparer PPO, SAC et TD3 en commande directe sur la même phase. Relier leurs modes d’exploration aux comportements observés.                |
| **Expérimentations** | Lancer un Sweep W&B sur le taux, γ et l’entropie de PPO. Sélectionner en développement, puis confirmer sur de nouvelles graines.           |
| **Analyse**           | Montrer les résultats par graine, les intervalles et les causes d’échec. Retenir deux conclusions étayées pour la soutenance.             |
