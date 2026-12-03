# Soutenance : 7 minutes, 19 étapes

Support : la démo en mode présentation (`demo/web`, `?mode=presentation`). Ce document donne, étape par étape, qui
parle, combien de temps, les appuis sur → et l'essentiel à dire. Les phrases sont des repères, pas un texte à lire.

## Avant de commencer

```
cd demo/web && npm run dev        # puis ouvrir http://localhost:5173/?mode=presentation
```

- Plein écran (⌃⌘F sur Mac, F11 ailleurs), et un clic dans la page : le navigateur n'autorise le son qu'après un geste.
- Tester la télécommande sur l'étape 1 : → avance, ← recule. S coupe le son, H masque l'interface.
- Si la démo ne démarre pas : la vidéo `demo/export/out/demo-atterrissage.mp4` (sur le Mac de Mathis ; elle date
  d'avant le modèle final, les vols du modèle final n'y sont pas).

## Les touches

Chaque appui sur → (ou espace, Entrée, télécommande) fait une seule chose :

| À l'écran                       | →                                             |
| --------------------------------- | ---------------------------------------------- |
| un arrêt sur image (étiquettes) | le vol reprend                                 |
| un vol en cours                   | va au résultat du vol (ou au prochain arrêt) |
| le résultat du vol               | étape suivante                                |

Maj + → : étape suivante sans attendre. ← : étape précédente. R : rejouer l'étape. On peut aussi laisser un vol se
jouer en parlant (10 à 15 s) et n'appuyer qu'à la fin.

## Répartition

| Qui     | Étapes | Durée   | Fil                                              |
| ------- | ------- | -------- | ------------------------------------------------ |
| Hugo    | 1 à 4  | 2 min    | le problème et le MDP                           |
| Quentin | 5 à 7  | 1 min 45 | les phases et nos trois approches                |
| Mathis  | 8 à 19 | 3 min 15 | la méthode retenue, les résultats, les limites |

Proposition à ajuster entre nous : chacun parle d'un seul bloc, sans aller-retour.

## Le déroulé

### Hugo : le problème et le MDP (2 min)

**1. Titre** (10 s, → ×1)
« Nous avons appris à une IA à poser une fusée sur une barge en mer, par apprentissage par renforcement. »

**2. Notre problème** (30 s, → ×1)

- Une fusée de 10 m et d'une tonne, un moteur orientable, quatre jambes.
- Elle part entre 80 et 120 m, jusqu'à 30 m de côté, déjà en train de tomber.
- Réussir : quatre pieds sur le pont, moins de 2 m/s au contact, puis immobile.
- Personne ne lui donne de trajectoire : elle apprend seule, en simulation (MuJoCo).

**3. Vol : commandes au hasard** (30 s, → ×3)

- Arrêt « L'agent » : ce que l'IA commande. Le moteur (60 à 100 % de poussée), l'orientation de la tuyère, les
  propulseurs d'attitude. 10 décisions par seconde. → le vol reprend.
- « Avant d'apprendre, voilà ce que ça donne » : elle tombe à la mer. → résultat, → suite.

**4. Le MDP** (50 s, → ×1)

- Ce qu'elle voit : 27 mesures (position et vitesse par rapport au pont, orientation, rotation, pieds, carburant).
- Ce qu'elle fait : 6 actions continues.
- La récompense : un terme Φ qui la paie à chaque progrès vers une descente idéale, et à la fin +100 à +150 si
  elle se pose, −100 sinon. Payer seulement à la fin ne marchait pas : l'agent apprenait à planer.

### Quentin : les phases et les approches (1 min 45)

**5. Une difficulté de plus par phase** (30 s, → ×1)

- Cinq phases, chacune ajoute une difficulté : barge qui dérive, carburant limité (le moteur ne descend pas sous
  60 % : impossible de rester en l'air), vagues, vent.
- Les objectifs vont de 95 % à 75 %. Notre meilleur dépasse 98 % partout, sur 500 vols jamais vus.

**6. Vol : phase 0** (30 s, → ×4)

- Le premier atterrissage appris seul. Arrêt « Réussir » au contact : les critères de réussite. → reprend,
  → résultat, → suite.

**7. Nos trois approches** (45 s, → ×1)

- Trois pistes en parallèle : PPO direct, SAC, TD3 ; un relais de deux agents, et SAC qui corrige un
  pilote automatique (Quentin) ; PPO avec un réseau conçu pour le problème (Mathis).
- Conclusion commune : seul, PPO apprend plus vite et plus sûrement que SAC, TD3 et TQC. C'est la méthode que
  Mathis détaille maintenant.

### Mathis : la méthode, les résultats, les limites (3 min 15)

**8. Notre méthode : PPO** (30 s, → ×1)

- PPO, entraîné en phase 2 seulement. Deux choix qui comptent : un horizon long (γ = 0,998, environ 50 s), et un
  curriculum qui commence par des départs bas.
- Une contrainte réaliste : un seul allumage, comme un Falcon 9. Une fois allumé, le moteur ne coupe plus : l'agent
  doit choisir le bon moment.

**9. Notre réseau** (30 s, → ×1)

- Un encodeur par type de mesure (guidage, attitude, contexte), normalisé, puis une fusion : mètres, radians et
  kilos ne se mélangent qu'après.
- L'acteur et le critique ont chacun leur encodeur : en phase 2, de 90 % à 99,5 %. Un réseau deux fois plus large
  n'apporte rien.

**10. Ce qui a vraiment compté** (30 s, → ×1)

- Les changements qui ont fait les grands sauts, mesurés à chaque fois sur plusieurs entraînements.
- Insister sur la dernière ligne : d'un entraînement à l'autre, le hasard pèse beaucoup (92 % en moyenne). On en
  fait quatre et on garde le meilleur, choisi sur 1 500 vols qui n'ont servi ni à entraîner ni à évaluer.

**11 à 15. Les vols** (1 min 10, → ×2 par vol ; ×3 pour le vol 13)

- 11 · Le modèle de phase 0 avec du carburant limité : il touche trop vite. 12 · Le modèle final, même départ :
  posée, un seul allumage.
- 13 · Arrêt « La barge bouge » : le pont monte, descend, penche, et la fusée ne voit pas la houle à venir. Un
  ancien modèle échoue. 14 · Le modèle final, même départ : posée. Il n'a jamais été entraîné avec des vagues.
- 15 · Le départ le plus difficile du contrat, 29 m à côté et penché de 10° : posée.

**16. Notre modèle final** (25 s, → ×1)

- 98 à 99 % sur 500 vols jamais vus en phases 2, 3 et 4, 95 à 96 % au contrat.
- Face à notre contrôleur écrit à la main : presque aussi fiable, 2 à 3 fois plus précis, plus rapide et plus
  économe en carburant.

**17. Ce qu'il reste à faire** (20 s, → ×1)

- Les échecs restants : départs très décalés et bas, le réservoir se vide pendant le rattrapage.
- Pour partir de plus haut, il faudrait la traînée de l'air.

**18 et 19. Bilan, merci** (10 s, → ×2)

## Questions probables

| Question                                                  | Réponse courte                                                                                                                                                                                                                                               |
| --------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Pourquoi PPO plutôt que SAC ?                            | Sur nos essais, SAC demandait 7 fois plus de données pour 95 % en phase 0, TD3 et TQC n'apprenaient pas. PPO, avec 8 simulations en parallèle, est stable et rapide sur ce problème.                                                                       |
| Pourquoi ne pas l'entraîner avec les vagues et le vent ? | Nous l'avons fait : réentraîner un modèle de phase 2 avec les vagues lui faisait oublier ce qu'il savait (de 71 % à environ 40 %), et l'entraîner directement dans le vent donne 72 %. Appris au calme, il encaisse les perturbations : 98 % en phase 4. |
| Vos résultats sont-ils significatifs ?                   | Chaque configuration est entraînée sur 4 graines (8 pour la dernière), et le modèle final est choisi sur 1 500 vols jamais vus. Le contrat (100 vols, graines réservées) ne sert qu'au score final.                                                     |
| Qu'est-ce qui n'a pas marché ?                           | Une observation repensée (68 % contre 92 %) : trop de changements à la fois. L'exploration gSDE (37 %). Un réseau plus large (aucun gain). Un guidage de « suicide burn » qui s'effondrait dès que le pont bouge.                                       |
| Pourquoi un seul allumage ?                               | C'est ce que fait un vrai booster. Une pénalité par allumage aurait été un compromis à régler ; la contrainte force l'agent à choisir le bon moment. Il vole plus vite et garde plus de carburant que notre contrôleur.                               |
| Combien de temps d'entraînement ?                        | 3 à 6 M de décisions, 40 à 80 min par entraînement sur un PC (8 simulations en parallèle, CPU).                                                                                                                                                          |
