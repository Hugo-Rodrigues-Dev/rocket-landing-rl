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

> « On a gardé PPO, entraîné uniquement en phase 2, sur 6 millions de décisions. »

- γ = 0,998 : l'agent regarde environ 50 s devant lui, donc l'atterrissage compte dès le départ.
- Curriculum : il commence à 2 m du pont, et on recule le départ dès qu'il réussit 80 % des vols.
- Un seul allumage : une fois allumé, le moteur ne coupe plus, comme sur un Falcon 9. Il doit choisir le bon moment.

**9. Notre réseau** (30 s, → ×1)

> « Chaque type de mesure passe dans son propre encodeur. Les mètres, les radians et les kilos ne se mélangent
> qu'après. »

- Ce qui a payé : un encodeur pour l'acteur, un autre pour le critique. Phase 2 : de 90 % à 99,5 %.
- Un réseau deux fois plus large n'apporte rien, et l'entraînement est 40 % plus lent.

**10. Ce qui a vraiment compté** (30 s, → ×1)

> « Voilà les cinq changements qui ont fait les vrais sauts. »

- Lire les chiffres, pas les phrases.
- Appuyer sur la dernière ligne : deux entraînements identiques ne donnent pas le même agent. On en lance 4 (92 %
  en moyenne), et on garde le meilleur, choisi sur 1 500 vols qui n'ont servi ni à l'entraînement ni au score.

**11 à 15. Les vols** (1 min 10, → ×2 par vol, ×3 pour le 13)

| Vol | À l'écran | À dire |
| --- | --- | --- |
| 11 | modèle de phase 0, carburant limité | « Ce modèle n'a jamais connu un moteur qui ne descend pas sous 60 %. Il touche à 8 m/s : trop brutal. » |
| 12 | modèle final, même départ | « Même départ : posée, en un seul allumage. » |
| 13 | arrêt « La barge bouge », puis un ancien modèle | « Le pont monte, descend et penche, et la fusée ne voit pas la vague suivante. Cet ancien modèle vide son réservoir juste avant de toucher. » |
| 14 | modèle final, même départ | « Le modèle final n'a jamais vu de vagues à l'entraînement. Il se pose. » |
| 15 | départ le plus difficile | « 29 m à côté de la barge, penchée de 10° : le départ le plus dur des 100 vols de test. Posée. » |

**16. Notre modèle final** (25 s, → ×1)

> « Sur 500 vols jamais vus par phase, il se pose à 98,8 %, 99 % et 98,4 %. Sur les 100 vols du contrat, 95 à
> 96 %. »

- Face à notre contrôleur écrit à la main, lui aussi à un seul allumage : un peu moins fiable (lui fait 100 %),
  mais 2 à 3 fois plus précis, plus rapide (8,2 s de vol contre 9,8 s) et plus économe (17,5 kg de carburant
  restant contre 12,2 kg).

**17. Ce qu'il reste à faire** (20 s, → ×1)

- Ses échecs : des départs très décalés et bas. Seul le moteur déplace la fusée sur le côté, et rattraper 30 m
  vide le réservoir.
- Le hasard de l'entraînement : 92 % en moyenne ; notre modèle est le meilleur de 4.
- Pour partir de plus haut, il faudrait ajouter la traînée de l'air.

**18 et 19. Bilan, merci** (10 s, → ×2)

> « Merci. Vous avez des questions ? »

## À savoir (Mathis)

- **La fusée** : 10 m, 1 000 kg à vide et 50 kg de carburant. Moteur coupé, ou de 60 à 100 % de 19 620 N (deux fois
  son poids à vide). Tuyère ±10°, propulseurs d'attitude. 10 décisions par seconde, 30 s au plus par vol.
- **Ce qu'elle voit** : 27 valeurs en phase 2, exprimées dans son propre repère. **Ce qu'elle fait** : 6 actions
  continues (poussée, tuyère sur deux axes, trois propulseurs).
- **La récompense** : r = γΦ(s') − Φ(s) − carburant brûlé + R_fin. Φ mesure l'écart à une vitesse de descente de
  référence. Cette forme ne change pas la meilleure politique (Ng et al., 1999). À la fin : +100 à +150 si elle se
  pose (plus près du centre, plus de points), de −50 à −100 pour un atterrissage dur, −100 pour les autres échecs,
  temps écoulé compris.
- **PPO** : γ = 0,998, écrêtage 0,2, 8 simulations × 1 024 pas par mise à jour, critique séparé, retours
  normalisés. 3 à 6 millions de décisions, 40 à 80 min par entraînement sur le PC (CPU).
- **Évaluation** : le contrat, ce sont 100 vols fixes (graines 10 000 à 10 099), politique sans hasard. Les « vols
  jamais vus » : 500 par phase (graines 30 000 à 30 499), utilisés pour choisir le modèle.

## Questions probables

| Question | Réponse courte |
| --- | --- |
| Pourquoi PPO plutôt que SAC ou TD3 ? | Sur nos essais, SAC demandait 7 fois plus de données pour atteindre 95 % en phase 0, et TD3 finissait par planer jusqu'à la fin du temps. PPO, avec 8 simulations en parallèle, apprend vite et de façon stable. |
| Pourquoi des actions continues, alors que le sujet conseille des actions discrètes ? | La poussée et l'orientation de la tuyère sont continues par nature. Découper 6 commandes en niveaux ferait exploser le nombre d'actions possibles. |
| Pourquoi ne pas l'entraîner avec les vagues et le vent ? | On l'a fait. Réentraîner le modèle de phase 2 avec les vagues lui faisait oublier ce qu'il savait (de 71 % à environ 40 %). Entraîné dans le vent : 72 %. Appris au calme, il encaisse : 95 % au contrat en phase 4. |
| Pourquoi le critique séparé aide-t-il autant ? | Les erreurs du critique se comptent en centaines. Quand l'acteur et le critique partagent leur encodeur, ces erreurs abîment aussi ce que voit l'acteur. |
| Vos résultats sont-ils fiables ? | Chaque configuration est entraînée 4 fois (8 pour la dernière), et le modèle final est choisi sur 1 500 vols jamais vus. Les 100 vols du contrat ne servent qu'au score final. |
| Qu'est-ce qui n'a pas marché ? | Une observation repensée (68 % contre 92 %), l'exploration gSDE (37 %), un réseau plus large (aucun gain), et un guidage qui laissait tomber la fusée plus longtemps avant de freiner : il s'effondrait dès que le pont bougeait. |
| Pourquoi un seul allumage ? | C'est ce que fait un vrai booster. Une pénalité par allumage aurait été un compromis à régler ; la contrainte oblige l'agent à choisir le bon moment. Il vole plus vite et garde plus de carburant que notre contrôleur. |
