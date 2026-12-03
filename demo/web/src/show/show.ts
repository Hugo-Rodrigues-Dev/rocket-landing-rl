/**
 * Les vols de l'histoire (story/story.ts) et ce qu'il faut en montrer à chaque instant, pour la présentation
 * (show/presentation.ts) et pour le teaser (show/teaser.ts, qui ne prend que les vols) :
 * - certains vols s'arrêtent sur image (`stops`) : la caméra s'approche, des étiquettes expliquent, puis tout reprend ;
 * - pour chaque vol : titre du chapitre au début du premier vol d'un chapitre, découpage de caméra calé sur le contact
 *   (téléobjectif depuis la mer tant que la fusée est haute, poursuite, caméra du pont autour du contact, orbite lente
 *   ensuite), verdict après le contact, graphique d'évolution à la fin du chapitre.
 */
import { aftermathOf, failed } from "../effects/failure";
import type { Flight } from "../flight/flight";
import type { CameraMode } from "../scene/cameras";
import { BEATS, CHAPTERS, type Beat, type Chapter, type Slide, type Stop } from "../story/story";

/** Un vol de l'histoire, placé dans le temps (s, depuis le début de l'étape de présentation). */
export interface Segment {
  beat: Beat;
  chapter: Chapter;
  flight: Flight;
  start: number;
  /** Instant où la fusée touche le pont (ou la mer, ou la fin du vol). */
  contact: number;
  end: number;
  firstOfChapter: boolean;
  lastOfChapter: boolean;
  /** Arrêts sur image, dans l'ordre : `at` en s de vol depuis le départ. */
  stops: { at: number; stop: Stop }[];
}

/** Ce qu'il faut montrer à un instant donné. */
export interface StoryFrame {
  segment: Segment;
  /** Instant du vol. */
  t: number;
  /** Fusée visible (non : barge seule). */
  rocket: boolean;
  camera: CameraMode;
  card: Slide | null;
  chapterTitle: boolean;
  verdict: boolean;
  chart: boolean;
  /** Arrêt sur image en cours, et son avancement (0 … 1). */
  stop: Stop | null;
  stopProgress: number;
}

const HOLD = 5; // s au moins entre un contact et le vol suivant
const FAILURE_HOLD = 7; // s : le temps de voir l'explosion ou la chute
const CHART_HOLD = 11; // s : le graphique de fin de chapitre a le temps d'être lu
const CHAPTER_TITLE = 5; // s : titre du chapitre au début de son premier vol
const AFTER_STOP = 4; // s de poursuite après un arrêt sur image

/** Découpage de caméra autour du contact (`rel` = instant − contact), en mesures de `bar` s. */
export function cameraFor(rel: number, bar: number): CameraMode {
  return rel >= 2 * bar ? "orbit" : rel >= -2 * bar ? "deck" : rel >= -6 * bar ? "chase" : "tele";
}

/** Les vols de l'histoire, dans l'ordre, sans placement. */
export function storySegments(flights: Flight[]): Segment[] {
  return BEATS.map((beat, i) => ({
    beat,
    chapter: CHAPTERS[beat.chapter],
    flight: flights[i],
    start: 0,
    contact: 0,
    end: 0,
    firstOfChapter: i === 0 || BEATS[i - 1].chapter !== beat.chapter,
    lastOfChapter: i === BEATS.length - 1 || BEATS[i + 1].chapter !== beat.chapter,
    stops: (beat.stops ?? [])
      .map((stop) => ({
        at: stop.at === "contact" ? flights[i].contactTime - flights[i].start + 0.3 : stop.at,
        stop,
      }))
      .sort((a, b) => a.at - b.at),
  }));
}

/** Temps du segment (s depuis son départ) → temps de vol (s depuis le départ du vol), arrêts retirés. */
export function flightClock(
  s: Segment,
  local: number,
): { flight: number; stop: Stop | null; progress: number; sinceStop: number } {
  let shift = 0;
  let sinceStop = Infinity;
  for (const { at, stop } of s.stops) {
    if (local < at + shift) break;
    if (local < at + shift + stop.hold) return { flight: at, stop, progress: (local - at - shift) / stop.hold, sinceStop: 0 };
    shift += stop.hold;
    sinceStop = local - (at + shift);
  }
  return { flight: local - shift, stop: null, progress: 0, sinceStop };
}

/** Durée des arrêts avant (`before` vrai) ou après le contact. */
const holds = (s: Segment, before: boolean) =>
  s.stops.filter(({ at }) => at < s.flight.contactTime - s.flight.start === before).reduce((sum, { stop }) => sum + stop.hold, 0);

/** Temps à laisser après le contact du vol `s`. */
export function holdAfter(s: Segment): number {
  const base = s.lastOfChapter && s.chapter.chart ? CHART_HOLD : failed(s.flight) ? FAILURE_HOLD : HOLD; // échec : voir la suite
  return base + holds(s, false);
}

/** Durée du segment jusqu'au contact, arrêts compris. */
export const leadOf = (s: Segment) => s.flight.contactTime - s.flight.start + holds(s, true);

/** Les overlays d'un vol à l'instant `time` (même horloge que le segment). */
export function segmentFrame(s: Segment, time: number, bar: number): Omit<StoryFrame, "card" | "rocket"> {
  const clock = flightClock(s, time - s.start);
  const rel = time - s.contact;
  const free = clock.stop === null; // pendant un arrêt, seules ses étiquettes s'affichent
  // un échec se regarde de loin : plan large depuis la mer dès que le vol est perdu
  const lost = failed(s.flight) && clock.flight > s.flight.end - s.flight.start - 0.4;
  return {
    segment: s,
    t: Math.min(s.flight.end + aftermathOf(s.flight), s.flight.start + clock.flight),
    // autour d'un arrêt, la poursuite (fusée et pont dans le cadre) : l'approche et le retour restent lisibles
    camera: lost ? "wide" : clock.sinceStop < AFTER_STOP ? "chase" : cameraFor(rel, bar),
    chapterTitle: free && s.firstOfChapter && time - s.start < CHAPTER_TITLE,
    verdict: free && rel > 1 && time < s.end - 0.6,
    chart: free && s.lastOfChapter && !!s.chapter.chart && rel > 2.5 && time < s.end - 0.6,
    stop: clock.stop,
    stopProgress: clock.progress,
  };
}
