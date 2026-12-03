/**
 * Le modèle présenté comme « modèle final » : la seule source de ses chiffres et de ses caractéristiques dans la démo
 * et la présentation (story.ts s'en sert partout).
 *
 * Pour passer à un nouveau modèle :
 * 1. remplacer les valeurs ci-dessous (évaluation du contrat, graines 10 000 à 10 099, et l'évaluation large) ;
 * 2. réexporter avec lui les vols de l'histoire qu'il pilote : 04, 06, 07, 08 et 09 (README, « Régénérer ») ;
 * 3. vérifier les textes qui le décrivent dans story.ts (recherche : MODEL).
 */
export const MODEL = {
  /** Fichier du modèle (players/mathis/models/). */
  file: "ppo-final-phase2",
  algorithm: "PPO",
  /** Ce qui le distingue, en quelques mots. */
  feature: "un seul allumage",
  trainedOn: "phase 2",
  decisions: "6 millions",
  /** Contrat : 100 vols par phase, graines 10 000 à 10 099 (sélection sur le PC d'entraînement). */
  contract: {
    phase2: "95 %",
    phase3: "96 %",
    phase4: "95 %",
    precision2: "0,94 m",
    precision3: "1,05 m",
    precision4: "1,27 m",
    impact2: "1,3 m/s",
  },
  /** Évaluation large, départs jamais vus (graines 30 000 à 30 499), qui a choisi ce modèle parmi 4. */
  wide: {
    flights: 500,
    seeds: "30 000 à 30 499",
    phase2: "98,8 %",
    phase3: "99,0 %",
    phase4: "98,4 %",
    phase2Value: 98.8,
    phase3Value: 99.0,
    phase4Value: 98.4,
    precision: "1,0 m",
  },
  /** Allumages du moteur par vol : un seul, imposé (il ne coupe plus avant le contact). */
  ignitions: "1",
  /** Contre le contrôleur écrit à la main à un seul allumage (phase 2, contrat). */
  versusController: { flight: "8,2 s de vol contre 9,8 s", fuel: "17,5 kg contre 12,2 kg" },
} as const;
