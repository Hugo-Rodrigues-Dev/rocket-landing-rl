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
  file: "ppo-separe-phase2",
  algorithm: "PPO",
  /** Ce qui le distingue, en quelques mots. */
  feature: "critique séparé",
  trainedOn: "phase 2",
  decisions: "3 millions",
  /** Contrat : 100 vols par phase, graines 10 000 à 10 099. */
  contract: { phase2: "100 %", phase3: "98 %", precision2: "0,68 m", precision3: "0,77 m", impact2: "1,2 m/s" },
  /** Évaluation large, départs jamais vus. */
  wide: { flights: 500, seeds: "30 000 à 30 499", phase2: "100 %", phase3: "98,6 %", phase3Value: 98.6, precision: "0,7 m" },
  /** Allumages du moteur par vol. */
  ignitions: "≈ 14",
} as const;
