/**
 * Le mode démo : un teaser d'environ 45 s sur un extrait du morceau, pour une classe qui découvre le projet. Il ne
 * raconte pas la soutenance : des vols, quelques mots, en quatre temps.
 *
 *   1. le chaos (partie énergique, 4 mesures) : deux vols ratés, « Essai » puis « Erreur » à l'impact ;
 *   2. le silence (le break) : une phrase sur le noir, puis la descente d'un départ difficile ;
 *   3. le drop : la fusée touche le pont sur le premier temps du drop ; puis une réussite avec les vagues ;
 *   4. le final : une dernière réussite, sur laquelle la caméra s'approche lentement : le chiffre ; puis l'image
 *      s'assombrit sous le titre et s'éteint, le titre seul s'efface avec la musique.
 *
 * Mise en scène :
 * - un plan, un angle : travelling à hauteur de la fusée, contre-plongée depuis le pont (la fusée plonge sur nous),
 *   poursuite, et le téléobjectif depuis la mer pour les deux grands moments ; tous filment du même côté
 *   (scene/cameras.ts) ;
 * - dans un vol, on ne coupe que sur un temps fort : le drop (l'éclair couvre la coupe), le début du final ;
 * - transitions : coupe franche dans le chaos (sur la mesure), coupe au noir sur le break, fondu lent à sa sortie,
 *   passage au noir bref entre les plans du montage ;
 * - chaque texte dure ce qu'il faut pour le lire : un mot une mesure, une ligne ~2 mesures, le chiffre et le titre plus.
 *
 * Tout s'écrit en mesures autour du drop (0 : le vol principal touche le pont). Le drop est la première mesure dont
 * l'énergie double d'un coup (music.json) ; sans musique, le même montage se joue à 129 bpm.
 */
import type { Analysis } from "../audio/music";
import { aftermathOf } from "../effects/failure";
import type { Flight } from "../flight/flight";
import type { CameraMode } from "../scene/cameras";
import { MODEL } from "../story/model";
import { verdict } from "../story/story";
import { storySegments, type Segment } from "./show";

/** Un texte, de `from` à `to` (mesures). Chaque sorte a sa place et sa typographie (ui/teaser.ts). */
export interface Caption {
  from: number;
  to: number;
  kind: "word" | "line" | "lower" | "verdict" | "numbers" | "title";
  text: string;
  sub?: string;
  /** Titre final : la ligne sous le sous-titre. */
  foot?: string;
  bad?: boolean;
  /** Chiffre qui compte jusqu'à `value` (%). */
  figure?: { value: number; label: string };
}

/** Un plan : un vol de l'histoire (index dans BEATS), une caméra, le contact du vol placé à la mesure `contact`. */
interface Shot {
  beat: number;
  from: number;
  camera: CameraMode;
  contact: number;
}

export interface TeaserFrame {
  segment: Segment;
  /** Instant du vol. */
  t: number;
  rocket: boolean;
  camera: CameraMode;
  captions: Caption[];
  /** Noir par-dessus l'image (0 … 1) ; éclair blanc sur le drop (0 … 1). */
  black: number;
  flash: number;
  /** Rapprochement de la caméra (1 : cadrage normal) ; position du teaser en mesures. */
  zoom: number;
  bars: number;
  /** Position dans le morceau (s) et volume de la musique (0 … 1). */
  music: number;
  volume: number;
}

const START = -12; // mesures avant le drop : début de la partie énergique
const BREAK = [-8, -4.5]; // noir du break : coupe franche, puis fondu d'une mesure
const DIPS = [2, 5, 8]; // passages au noir entre les plans du montage, et vers le final
const DIP = 0.15; // mesure, de part et d'autre de la coupe
const OUTRO = 10.25; // l'image s'assombrit sous le titre
const END = 14;
const DEFAULT_BPM = 129;

const HERO = 6; // 07-adaptation-decalage : départ à 29 m de la barge, penchée de 10°

/**
 * Les plans, dans l'ordre ; chacun dure jusqu'au suivant. Un angle par plan, le téléobjectif pour les deux grands
 * moments (la descente du vol principal, le final), les autres au plus près de l'action.
 */
const SHOTS: Shot[] = [
  { beat: 0, from: -12, camera: "track", contact: -11 }, // commandes au hasard : on l'accompagne jusqu'à la mer
  { beat: 2, from: -10, camera: "low", contact: -9 }, // trop brutal : elle plonge sur nous et explose plein cadre
  { beat: HERO, from: -8, camera: "tele", contact: 0 }, // sous le noir jusqu'à −4,5 : la longue descente
  { beat: HERO, from: 0, camera: "low", contact: 0 }, // la coupe du drop : elle se pose devant nous
  { beat: 5, from: 2, camera: "chase", contact: 4 }, // avec les vagues : de côté, le pont penche sous elle
  { beat: 7, from: 5, camera: "track", contact: 7 }, // la barge dérive : on la suit jusqu'au pont
  { beat: 7, from: 8, camera: "tele", contact: 7 }, // le final : la fusée posée, de loin, la caméra s'approche
];

const ramp = (x: number, a: number, b: number) => Math.min(1, Math.max(0, (x - a) / (b - a)));
const smooth = (x: number) => (x <= 0 ? 0 : x >= 1 ? 1 : x * x * (3 - 2 * x));

export class Teaser {
  /** Durée (s). */
  readonly duration: number;
  private readonly segments: Segment[];
  private readonly captions: Caption[];
  private readonly bar: number;
  private readonly musicStart: number;

  constructor(flights: Flight[], analysis: Analysis | null) {
    this.segments = storySegments(flights);
    this.bar = (4 * 60) / (analysis?.bpm ?? DEFAULT_BPM);
    const drop = analysis ? dropOf(analysis, this.bar) : -START * this.bar;
    this.musicStart = drop + START * this.bar;
    this.duration = (END - START) * this.bar;

    const landed = verdict(flights[HERO].result);
    const w = MODEL.wide;
    const rate = (w.phase2Value + w.phase3Value + w.phase4Value) / 3; // autant de vols par phase
    this.captions = [
      { from: -12, to: -11, kind: "word", text: "Essai" },
      { from: -11, to: -10, kind: "word", text: "Erreur", bad: true },
      { from: -10, to: -9, kind: "word", text: "Essai" },
      { from: -9, to: -8, kind: "word", text: "Erreur", bad: true },
      { from: -7.75, to: -4.75, kind: "line", text: "Personne ne lui a appris à atterrir", sub: "Une IA a appris seule, en essayant" },
      { from: -3.5, to: -1.5, kind: "lower", text: "Départ loin de la barge", sub: "29 m à côté, fusée penchée de 10°" },
      { from: 0.1, to: 1.6, kind: "verdict", text: landed.title, sub: landed.detail },
      { from: 2.25, to: 4, kind: "lower", text: "Avec les vagues", sub: "le pont monte, descend et penche" },
      { from: 5.25, to: 7, kind: "lower", text: "La barge dérive", sub: "il faut la rattraper" },
      {
        from: 8,
        to: OUTRO,
        kind: "numbers",
        text: `Sur ${(3 * w.flights).toLocaleString("fr-FR")} vols qu'elle n'avait jamais vus`,
        figure: { value: rate, label: "d'atterrissages réussis" },
      },
      {
        from: OUTRO + 0.5,
        to: END - 0.5,
        kind: "title",
        text: "Atterrissage autonome",
        sub: "Apprentissage par renforcement",
        foot: "Hugo · Quentin · Mathis",
      },
    ];
  }

  /** Ce qu'il faut montrer à l'instant `time` du teaser (s). */
  frame(time: number): TeaserFrame {
    const b = START + time / this.bar; // mesures depuis le drop
    const shot = SHOTS.reduce((current, s) => (b >= s.from ? s : current), SHOTS[0]);
    const segment = this.segments[shot.beat];
    const f = segment.flight;
    const t = Math.min(f.end + aftermathOf(f), Math.max(f.start, f.contactTime + (b - shot.contact) * this.bar));
    const [breakStart, breakEnd] = BREAK;
    const dip = Math.max(0, ...DIPS.map((d) => smooth(1 - Math.abs(b - d) / DIP)));
    return {
      segment,
      t,
      rocket: true,
      camera: shot.camera,
      captions: this.captions.filter((c) => b >= c.from && b < c.to),
      black: Math.max(
        1 - smooth(ramp(b, START, START + 0.5)), // ouverture
        b >= breakStart ? 1 - smooth(ramp(b, breakEnd, breakEnd + 1)) : 0, // le break
        dip,
        0.55 * smooth(ramp(b, OUTRO, OUTRO + 0.75)), // l'image s'assombrit sous le titre…
        smooth(ramp(b, END - 2.25, END - 1)), // … puis s'éteint ; le titre reste seul un instant
      ),
      flash: b >= 0 ? Math.exp(-b * this.bar * 3) : 0,
      zoom: 1 + 0.3 * smooth(ramp(b, 8, END)), // le final : la caméra s'approche de la fusée posée
      bars: b,
      music: this.musicStart + time,
      volume: ramp(b, START, START + 0.25) * (1 - ramp(b, END - 2, END)),
    };
  }
}

/** Le drop : la première mesure dont l'énergie double d'un coup ; à défaut, le premier drop détecté. */
function dropOf(a: Analysis, bar: number): number {
  const { rate, values } = a.energy;
  const energy = (t: number) => {
    const slice = values.slice(Math.round(t * rate), Math.round((t + bar) * rate));
    return slice.reduce((sum, v) => sum + v, 0) / Math.max(1, slice.length);
  };
  // pas avant 12 mesures : l'extrait commence 12 mesures avant le drop
  for (let t = a.bar0 - START * bar; t + bar < a.duration; t += bar) {
    const e = energy(t);
    if (e > 0.45 && e > 1.8 * energy(t - bar)) return t;
  }
  return a.drops[0] ?? -START * bar;
}
