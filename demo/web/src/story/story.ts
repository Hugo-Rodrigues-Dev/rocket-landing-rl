/**
 * L'histoire racontée par la démo et par la présentation : ce qu'on dit, dans quel ordre, avec quels vols, quels
 * arrêts sur image et quels chiffres.
 *
 * - démo (show/show.ts) : les vols et quelques arrêts, sur la musique, peu de texte ;
 * - présentation (show/presentation.ts) : la soutenance, en sections numérotées ; des panneaux (MDP, méthode,
 *   résultats) entre les vols ; l'orateur avance tout à la main.
 *
 * Les vols sont de vrais vols rejoués (web/public/flights/story/, voir le README). Les chiffres viennent du code
 * (players/mathis/src/rocket_mathis : config.py, observation.py, reward.py, scene.xml), du journal du projet
 * (players/mathis/README.md) et, pour SAC, TD3 et TQC, des journaux de Hugo et Quentin (branche main :
 * players/hugo/docs/EXPERIENCES.md, players/quentin/MODELE_REFERENCE.md). Le modèle final est décrit dans model.ts.
 */
import type { FlightResult } from "../flight/flight";
import type { Label } from "../ui/annotations";
import { math, mi, mn, mo, paren, row, sub, text } from "./math";
import { MODEL } from "./model";
import { NETWORK_DIAGRAM } from "./network";

/** Un carton plein écran : titre, lignes, et éventuellement de grands chiffres. */
export interface Slide {
  title: string;
  lines: string[];
  numbers?: { value: string; label: string }[];
}

/** Barres horizontales : un taux de réussite par version, avec l'objectif. */
export interface Chart {
  title: string;
  threshold: number;
  thresholdLabel: string;
  bars: { label: string; value: number }[];
}

export interface Chapter {
  kicker: string;
  title: string;
  /** Une ligne, sous le titre du chapitre. */
  summary: string;
  chart?: Chart;
}

/** Cadrages des arrêts sur image (main.ts les calcule à partir des points de la fusée et de la barge). */
export type ShotName = "agent" | "legs" | "barge";

/** Arrêt sur image : le vol se fige, la caméra s'approche, des étiquettes apparaissent, puis tout reprend. */
export interface Stop {
  /** Instant du vol, en s depuis son départ (0 : on commence sur le gros plan), ou « contact ». */
  at: number | "contact";
  /** Durée de l'arrêt en démo (s), approche et retour compris ; en présentation, il attend l'orateur. */
  hold: number;
  shot: ShotName;
  title: string;
  line: string;
  labels: Label[];
}

/** Un vol de l'histoire. */
export interface Beat {
  file: string;
  chapter: number;
  /** Qui pilote : « Commandes au hasard », « Modèle final »… */
  pilot: string;
  /** Sous le verdict : ce que le vol montre. */
  why: string;
  /** Démo : le contact tombe sur un drop du morceau (`drop`), `bars` mesures plus tard. */
  anchor?: { drop: number; bars?: number };
  stops?: Stop[];
  /** Présentation seulement. */
  presentOnly?: boolean;
}

export const INTRO: Slide[] = [
  {
    title: "Atterrissage autonome",
    lines: ["Une intelligence artificielle apprend seule, par essais et erreurs, à poser une fusée sur une barge en mer"],
  },
];

export const CHAPTERS: Chapter[] = [
  { kicker: "Point de départ", title: "Elle ne sait rien", summary: "Avant tout apprentissage, ses commandes sont tirées au hasard" },
  { kicker: "Phase 0", title: "Une barge immobile", summary: "Barge fixe, carburant illimité" },
  {
    kicker: "Phase 2",
    title: "Carburant limité",
    summary: "50 kg de carburant, poussée d'au moins 60 % : impossible de rester en l'air",
    chart: {
      title: "Réussite en phase 2, version après version",
      threshold: 85,
      thresholdLabel: "objectif 85 %",
      bars: [
        { label: "Premier modèle", value: 51 },
        { label: "Carburant compté dans la récompense", value: 84 },
        { label: "Réglages affinés", value: 90 },
        { label: `Modèle final (${MODEL.feature})`, value: MODEL.wide.phase2Value },
      ],
    },
  },
  {
    kicker: "Phase 3",
    title: "Les vagues",
    summary: "Le pont monte, descend et penche",
    chart: {
      title: "Réussite avec les vagues, version après version",
      threshold: 80,
      thresholdLabel: "objectif 80 %",
      bars: [
        { label: "Entraîné directement avec les vagues", value: 17 },
        { label: "Guidé au début par un pilote automatique", value: 51 },
        { label: "Modèle de phase 2, tel quel", value: 71 },
        { label: "Pont et jambes plus réalistes", value: 91 },
        { label: "Modèle final", value: MODEL.wide.phase3Value },
      ],
    },
  },
  { kicker: "Phase 3", title: "S'adapter", summary: "Départs décalés et penchés, pont qui bouge : le même modèle corrige" },
  { kicker: "Limite", title: "Ses rares échecs", summary: "Départ très décalé et bas : le réservoir se vide avant d'avoir rattrapé la barge" },
];

const AGENT: Stop = {
  at: 0,
  hold: 9,
  shot: "agent",
  title: "L'agent",
  line: "10 décisions par seconde, à partir de 27 mesures",
  labels: [
    { at: "top", to: "bodyBottom", text: "10 m", side: "left" },
    { at: "rcs", text: "Propulseurs d'attitude", side: "right" },
    { at: "body", text: "1 000 kg à vide + 50 kg de carburant", side: "right", dy: 30 },
    { at: "nozzle", text: "Moteur : coupé, ou 60 à 100 % · tuyère ±10°", side: "right", dy: 30 },
    { at: "foot", text: "4 jambes amorties", side: "left", dy: 20 },
  ],
};

const SUCCESS: Stop = {
  at: "contact",
  hold: 6,
  shot: "legs",
  title: "Réussir",
  line: "Sinon l'épisode est perdu",
  labels: [
    { at: "foot", text: "4 pieds sur le pont", side: "left", dy: 30 },
    { at: "base", text: "Moins de 2 m/s au contact", side: "right", dy: -60 },
    { at: "base", text: "Puis immobile : < 0,2 m/s et < 0,1 rad/s", side: "right", dy: 10 },
  ],
};

const WAVES: Stop = {
  at: 0,
  hold: 6.5,
  shot: "barge",
  title: "La barge bouge",
  line: "La fusée ne voit ni la houle à venir ni la trajectoire de la barge",
  labels: [
    { at: "deck", text: "Pont : ±0,5 m en hauteur", side: "right", dy: -70 },
    { at: "deck", text: "Dérive jusqu'à 3 m/s", side: "right", dy: 10 },
    { at: "deckEdge", text: "Bascule jusqu'à ±2,1°", side: "left" },
  ],
};

export const BEATS: Beat[] = [
  { file: "01-hasard.json", chapter: 0, pilot: "Commandes au hasard", why: "Le point de départ de l'apprentissage", stops: [AGENT] },
  {
    file: "02-barge-fixe.json",
    chapter: 1,
    pilot: "Modèle de phase 0",
    why: "Premier atterrissage appris seul",
    anchor: { drop: 0 },
    stops: [SUCCESS],
  },
  {
    file: "03-carburant-echec.json",
    chapter: 2,
    pilot: "Modèle de phase 0",
    why: "Il n'a jamais appris un moteur qui ne descend pas sous 60 %",
  },
  { file: "04-carburant-reussite.json", chapter: 2, pilot: "Modèle final · même départ", why: "Même départ, posée en un seul allumage" },
  {
    file: "05-vagues-echec.json",
    chapter: 3,
    pilot: "Modèle de phase 2, version 1",
    why: "Réservoir vide juste avant le contact",
    stops: [WAVES],
  },
  { file: "06-vagues-reussite.json", chapter: 3, pilot: "Modèle final · même départ", why: "Entraîné sans vagues, il se pose" },
  {
    file: "07-adaptation-decalage.json",
    chapter: 4,
    pilot: "Modèle final · départ à 29 m du centre, penché de 10°",
    why: "Le départ le plus difficile du contrat",
    anchor: { drop: 1 },
  },
  {
    file: "08-adaptation-derive.json",
    chapter: 4,
    pilot: "Modèle final · départ à 30 m du centre",
    why: "Il rejoint la barge qui dérive",
    anchor: { drop: 1, bars: 16 },
  },
  {
    file: "09-limite.json",
    chapter: 5,
    pilot: "Modèle final",
    why: "Un des 5 échecs sur 500 vols : parti à 30 m du centre et 91 m de haut, réservoir vide",
    presentOnly: true,
  },
];

export const OUTRO: Slide[] = [
  {
    title: "Le modèle final",
    lines: [`${MODEL.wide.flights} vols par phase, départs jamais vus à l'entraînement · un seul allumage, comme un vrai booster`],
    numbers: [
      { value: MODEL.wide.phase2, label: "posées en phase 2" },
      { value: MODEL.wide.phase3, label: "posées en phase 3, avec les vagues" },
      { value: MODEL.wide.phase4, label: "posées en phase 4, avec le vent" },
    ],
  },
  {
    title: "Merci",
    lines: ["Hugo · Quentin · Mathis", "Physique MuJoCo · chaque vol est rejoué tel qu'il a été simulé"],
  },
];

// ---------------------------------------------------------------------------------------- présentation

export const SECTIONS = ["Le problème", "Le MDP", "Les phases", "La méthode", "Résultats", "Limites"];

/** Un panneau de la présentation : texte structuré à gauche, la scène 3D à droite. */
export interface Panel {
  section: number;
  title: string;
  lead?: string;
  /** `numeric` : colonnes de chiffres, jamais coupées. */
  table?: { head: string[]; rows: string[][]; numeric?: boolean };
  /** Formules (MathML, voir math.ts), chacune avec une légende facultative. */
  formulas?: { math: string; note?: string }[];
  /** Schéma (SVG fixe, voir network.ts). */
  diagram?: string;
  bullets?: string[];
  foot?: string;
}

export type PresentStep =
  | { kind: "slide"; slide: Slide; after?: boolean }
  | { kind: "panel"; panel: Panel; after?: boolean }
  | { kind: "flight"; beat: number; section: number };

// la seule formule de la présentation : la récompense (notations de reward.py)
const PHI = (arg: string) => row(mi("Φ"), paren(arg));
const REWARD = math(
  sub(mi("r"), mi("t")),
  mo("="),
  mi("γ"),
  PHI(sub(mi("s"), row(mi("t"), mo("+"), mn("1")))),
  mo("−"),
  PHI(sub(mi("s"), mi("t"))),
  mo("−"),
  text("carburant brûlé"),
  mo("+"),
  sub(mi("R"), text("fin")),
);

/**
 * La soutenance : 6 minutes, 6 sections. Écrite par nous, pour la classe : peu de texte par écran, l'essentiel
 * se dit à l'oral.
 */
export const PRESENTATION: PresentStep[] = [
  { kind: "slide", slide: { title: "Atterrissage autonome d'une fusée", lines: ["Apprentissage par renforcement", "Hugo · Quentin · Mathis"] } },

  // 1 · le problème
  {
    kind: "panel",
    panel: {
      section: 0,
      title: "Notre problème",
      lead: "Poser une fusée sur une barge en mer, sans lui programmer de trajectoire : elle apprend seule, en simulation.",
      table: {
        head: ["", ""],
        rows: [
          ["La fusée", "10 m, 1 000 kg à vide, un moteur orientable, 4 jambes"],
          ["Le départ", "entre 80 et 120 m de haut, jusqu'à 30 m de côté, déjà en chute"],
          ["Réussir", "4 pieds sur le pont, moins de 2 m/s au contact, puis immobile"],
        ],
      },
    },
  },
  { kind: "flight", beat: 0, section: 0 },

  // 2 · le MDP
  {
    kind: "panel",
    panel: {
      section: 1,
      title: "Ce que notre agent voit, fait et vise",
      table: {
        head: ["", ""],
        rows: [
          ["Il voit (27 valeurs)", "sa position et sa vitesse par rapport au pont, son inclinaison, sa rotation, ses pieds au contact, son carburant"],
          ["Il décide (10 fois par seconde)", "quand allumer le moteur (une seule fois, puis 60 à 100 %), l'orientation de la tuyère, les propulseurs d'attitude"],
          ["Il est récompensé", "quand il se rapproche d'une descente idéale ; à la fin, +100 à +150 s'il se pose, −100 sinon"],
        ],
      },
      formulas: [
        {
          math: REWARD,
          note: "Φ mesure l'écart à la descente idéale (bonne vitesse, droite, sans tourner) : l'agent est payé à chaque progrès, pas seulement à la fin",
        },
      ],
    },
  },

  // 3 · les phases
  {
    kind: "panel",
    panel: {
      section: 2,
      title: "Une difficulté de plus par phase",
      table: {
        head: ["Phase", "Ce qui change", "Objectif", "Notre meilleur"],
        rows: [
          ["0", "barge immobile", "95 %", "100 %"],
          ["1", "la barge dérive", "90 %", "100 %"],
          ["2", "carburant limité, pas de vol stationnaire", "85 %", MODEL.wide.phase2],
          ["3", "vagues : le pont monte et penche", "80 %", MODEL.wide.phase3],
          ["4", "vent et rafales", "75 %", MODEL.wide.phase4],
        ],
      },
      foot: `Phases 2 à 4 : le modèle présenté ensuite, sur ${MODEL.wide.flights} vols jamais vus par phase, en un seul allumage.`,
    },
  },
  { kind: "flight", beat: 1, section: 2 },

  // 4 · la méthode
  {
    kind: "panel",
    panel: {
      section: 3,
      title: "Notre méthode : PPO",
      lead: `Entraîné en ${MODEL.trainedOn} seulement, sur ${MODEL.decisions} de décisions.`,
      table: {
        head: ["Réglage", "Valeur", "Ce que ça change"],
        rows: [
          ["Horizon γ", "0,998", "~50 s de futur : dès le départ, l'atterrissage compte"],
          ["Écrêtage ε", "0,2", "des mises à jour petites, un apprentissage stable"],
          ["Lot de données", "8 × 1 024", "8 simulations en parallèle"],
          ["Curriculum", "2 → 120 m", "départs bas d'abord, plus haut à 80 % de réussite"],
          ["Critique séparé", "2 réseaux", "l'acteur et le critique n'apprennent plus l'un contre l'autre"],
          ["Un seul allumage", "imposé", "le moteur ne coupe plus : choisir le bon moment"],
        ],
      },
    },
  },
  {
    kind: "panel",
    panel: {
      section: 3,
      title: "Notre réseau",
      lead: "Un encodeur par type de mesure, normalisé, puis une fusion : mètres, radians et kilos ne se mélangent qu'après.",
      diagram: NETWORK_DIAGRAM,
      foot: "Acteur et critique séparés : la phase 2 passe de 90 % à 99,5 %. Un réseau deux fois plus large n'apporte rien.",
    },
  },
  {
    kind: "panel",
    panel: {
      section: 3,
      title: "Ce qui a vraiment compté",
      table: {
        head: ["Ce que nous avons changé", "Effet"],
        rows: [
          ["Payer chaque progrès, pas seulement la fin", "avant, l'agent apprenait à planer : 0 % → 100 % en phase 0"],
          ["Compter le carburant dans la récompense", "phase 2 : 51 % → 84 %"],
          ["Séparer le critique de l'acteur", "phase 2 : 90 % → 99,5 %"],
          ["Ne pas réentraîner avec les vagues", "réentraîner faisait oublier ; le modèle de phase 2 tient seul"],
          ["Choisir sur des vols jamais vus", "4 entraînements (92 % en moyenne au contrat) : on garde le meilleur sur 1 500 vols jamais vus, 98,7 %"],
        ],
      },
    },
  },
  {
    kind: "panel",
    panel: {
      section: 3,
      title: "Nos trois approches",
      table: {
        head: ["Approche", "Résultat au contrat"],
        rows: [
          ["PPO, critique séparé, un seul allumage (Mathis)", `phases 0 à 4 · phase 4 : ${MODEL.contract.phase4}`],
          ["PPO, relais de deux agents (Quentin) : un pour l'approche, un pour les 2 derniers mètres", "phases 0 à 4 · phase 4 : 96 %"],
          ["PPO direct (Hugo)", "phase 0 : 98 % · phase 1 : 87 %"],
          ["SAC direct (Hugo)", "phase 0 : 95 %, avec 7 fois plus de données que PPO"],
          ["SAC qui corrige un pilote automatique (Quentin)", "phase 4 : 97 % ; le pilote seul fait déjà 98 %"],
          ["TD3 · TQC (Hugo)", "phase 0 : 40 % · 0 %"],
        ],
      },
      foot: "Seul, PPO apprend plus vite et plus sûrement que SAC, TD3 et TQC. Résultats de la dernière version de chaque branche.",
    },
  },

  // 5 · résultats
  { kind: "flight", beat: 2, section: 4 },
  { kind: "flight", beat: 3, section: 4 },
  { kind: "flight", beat: 4, section: 4 },
  { kind: "flight", beat: 5, section: 4 },
  { kind: "flight", beat: 6, section: 4 },
  {
    kind: "panel",
    after: true,
    panel: {
      section: 4,
      title: "Notre modèle final",
      table: {
        numeric: true,
        head: ["", "Phase 2", "Phase 3", "Phase 4"],
        rows: [
          [`${MODEL.wide.flights} vols jamais vus`, MODEL.wide.phase2, MODEL.wide.phase3, MODEL.wide.phase4],
          ["Contrat (100 vols)", MODEL.contract.phase2, MODEL.contract.phase3, MODEL.contract.phase4],
          ["Distance au centre", MODEL.contract.precision2, MODEL.contract.precision3, MODEL.contract.precision4],
          ["Contrôleur à la main", "100 % · 2,65 m", "100 % · 2,19 m", "97 %"],
        ],
      },
      foot: `Un seul allumage, comme le contrôleur : 2 à 3 fois plus précis, plus rapide (${MODEL.versusController.flight}), plus économe (${MODEL.versusController.fuel} restants).`,
    },
  },

  // 6 · limites
  {
    kind: "panel",
    after: true,
    panel: {
      section: 5,
      title: "Ce qu'il reste à faire",
      bullets: [
        "Ses rares échecs : départs très décalés et bas ; rattraper 30 m avec le seul moteur vide le réservoir",
        "Le plafond : 92 % en moyenne d'un entraînement à l'autre ; le modèle final est le meilleur de 4, choisi sur des vols jamais vus",
        "Partir de plus haut demanderait la traînée de l'air : sans elle, la chute libre n'a pas de vitesse limite",
      ],
    },
  },
  { kind: "slide", slide: OUTRO[0], after: true },
  { kind: "slide", slide: OUTRO[1], after: true },
];

const f1 = new Intl.NumberFormat("fr-FR", { minimumFractionDigits: 1, maximumFractionDigits: 1 });
const f0 = new Intl.NumberFormat("fr-FR", { maximumFractionDigits: 0 });

/** L'issue d'un vol, en mots simples : titre court et détail chiffré. */
export function verdict(r: FlightResult): { good: boolean; title: string; detail: string } {
  const speed = Math.abs(r.impact_speed ?? 0);
  const distance = r.distance_to_center ?? 0;
  const empty = r.fuel_remaining !== undefined && r.fuel_remaining <= 0.05;
  switch (r.outcome) {
    case "landed":
      return {
        good: true,
        title: "Posée",
        detail: `à ${f1.format(distance)} m du centre · ${f1.format(speed)} m/s au contact`,
      };
    case "hard_landing":
      return {
        good: false,
        title: "Trop brutal",
        detail: `${f1.format(speed)} m/s au contact (limite : 2 m/s)${empty ? " · réservoir vide" : ""}`,
      };
    case "water":
      return { good: false, title: "À la mer", detail: `à ${f0.format(distance)} m du centre de la barge` };
    case "crash":
      return { good: false, title: "Écrasée", detail: "la coque a heurté le pont" };
    case "out_of_bounds":
      return { good: false, title: "Perdue", detail: "sortie de la zone de vol" };
    default:
      return { good: false, title: "Temps écoulé", detail: "pas posée en 30 s" };
  }
}
