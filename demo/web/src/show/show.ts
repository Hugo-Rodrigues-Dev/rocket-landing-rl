/**
 * Le mode démo : l'histoire (story/story.ts) jouée d'un bout à l'autre sur la musique, sans couper.
 *
 * Tout se règle sur l'heure du spectacle (= position dans le morceau) :
 * - ouverture : la barge seule et les cartons d'introduction, répartis sur les mesures jusqu'au premier vol ;
 * - les vols de l'histoire, dans l'ordre. Certains touchent le pont sur un moment fort du morceau (`anchor` : un
 *   drop, ou N mesures après lui) ; les autres se répartissent entre eux, chaque contact sur un premier temps ;
 * - certains vols s'arrêtent sur image (`stops`) : la caméra s'approche, des étiquettes expliquent, puis tout reprend ;
 * - pour chaque vol : titre du chapitre au début du premier vol d'un chapitre, découpage de caméra calé sur les
 *   mesures du contact (téléobjectif depuis la mer tant que la fusée est haute, poursuite, caméra du pont autour du
 *   contact, orbite lente ensuite), verdict après le contact, graphique d'évolution à la fin du chapitre ;
 * - final : les chiffres du modèle final et les crédits, fondu au noir avec la fin du morceau.
 *
 * Sans musique, le même déroulé se joue sur un rythme fixe.
 */
import type { Analysis } from "../audio/music";
import { aftermathOf, failed } from "../effects/failure";
import type { Flight } from "../flight/flight";
import type { CameraMode } from "../scene/cameras";
import { BEATS, CHAPTERS, INTRO, OUTRO, type Beat, type Chapter, type Slide, type Stop } from "../story/story";

/** Un vol de l'histoire, placé dans le temps (s, heure du spectacle ou de l'étape de présentation). */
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

/** Ce qu'il faut montrer à un instant donné (démo et présentation). */
export interface StoryFrame {
  segment: Segment;
  /** Instant du vol. */
  t: number;
  /** Fusée visible (non : ouverture, barge seule). */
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

const FALLBACK_BAR = 2; // s, sans musique
const HOLD = 5; // s au moins entre un contact et le vol suivant
const FAILURE_HOLD = 7; // s : le temps de voir l'explosion ou la chute
const CHART_HOLD = 11; // s : le graphique de fin de chapitre a le temps d'être lu
const CHAPTER_TITLE = 5; // s : titre du chapitre au début de son premier vol
const AFTER_STOP = 4; // s de poursuite après un arrêt sur image
const OUTRO_DELAY = 6; // s entre le dernier contact et le final
const OUTRO_LENGTH = 22; // s

/** Découpage de caméra autour du contact (`rel` = instant − contact), en mesures. */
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

interface Timing {
  bar: number;
  bar0: number;
  drops: number[];
  duration: number;
}

export class ShowProgram {
  readonly segments: Segment[];
  readonly duration: number;
  readonly outroStart: number;
  private readonly cards: { start: number; end: number; slide: Slide }[] = [];
  private readonly bar: number;

  constructor(flights: Flight[], analysis: Analysis | null) {
    const timing: Timing = analysis
      ? { bar: (4 * 60) / analysis.bpm, bar0: analysis.bar0, drops: analysis.drops, duration: analysis.duration }
      : { bar: FALLBACK_BAR, bar0: 0, drops: [], duration: Infinity };
    this.bar = timing.bar;
    const segments = storySegments(flights).filter((s) => !s.beat.presentOnly);
    this.place(segments, timing);
    this.segments = segments;
    const last = segments[segments.length - 1];
    this.outroStart = last.contact + OUTRO_DELAY;
    segments.forEach((s, i) => (s.end = i + 1 < segments.length ? segments[i + 1].start : this.outroStart));
    this.duration = Math.min(timing.duration - 1, this.outroStart + OUTRO_LENGTH);

    // cartons : l'introduction remplit l'ouverture, le final remplit la fin ; chacun commence sur une mesure
    this.spread(INTRO, timing.bar0, segments[0].start - 0.4);
    this.spread(OUTRO, this.outroStart, this.duration - 0.5);
  }

  /** Les contacts : sur leurs ancres musicales s'il y en a, les autres répartis entre elles. */
  private place(segments: Segment[], timing: Timing): void {
    const { bar, bar0 } = timing;
    const beat = bar / 4; // chaque contact tombe sur un temps du morceau
    const snapUp = (t: number) => bar0 + Math.ceil((t - bar0) / beat - 1e-6) * beat;
    const snapDown = (t: number) => bar0 + Math.floor((t - bar0) / beat + 1e-6) * beat;
    const gap = (i: number) => holdAfter(segments[i - 1]) + leadOf(segments[i]); // contact i−1 → contact i
    const anchorOf = (s: Segment) => {
      const a = s.beat.anchor;
      return a && a.drop < timing.drops.length ? timing.drops[a.drop] + (a.bars ?? 0) * bar : undefined;
    };
    const anchors = segments.map(anchorOf);
    const contact: number[] = new Array(segments.length);

    // avant la première ancre : à rebours, au plus près (sans ancre : après une ouverture de 8 mesures)
    const first = anchors.findIndex((a) => a !== undefined);
    if (first < 0) contact[0] = snapUp(bar0 + 8 * bar + leadOf(segments[0]));
    else {
      contact[first] = anchors[first]!;
      for (let i = first - 1; i >= 0; i--) contact[i] = snapDown(contact[i + 1] - gap(i + 1));
    }
    // ensuite : vers l'ancre suivante en partageant la marge ; sans ancre, au plus près
    for (let i = Math.max(1, first + 1); i < segments.length; i++) {
      const earliest = contact[i - 1] + gap(i);
      const next = anchors.findIndex((a, k) => k >= i && a !== undefined);
      if (anchors[i] !== undefined) contact[i] = Math.max(anchors[i]!, snapUp(earliest));
      else if (next < 0) contact[i] = snapUp(earliest);
      else {
        let needed = 0;
        for (let k = i; k <= next; k++) needed += gap(k);
        const share = Math.max(0, anchors[next]! - contact[i - 1] - needed) / (next - i + 1);
        contact[i] = Math.max(snapUp(earliest), bar0 + Math.round((earliest + share - bar0) / beat) * beat);
      }
    }
    segments.forEach((s, i) => {
      s.contact = contact[i];
      s.start = contact[i] - leadOf(s);
    });
  }

  /** Répartit des cartons entre `from` et `to`, chacun commençant sur une mesure. */
  private spread(slides: Slide[], from: number, to: number): void {
    const step = (to - from) / Math.max(1, slides.length);
    const at = (k: number) => from + Math.round((k * step) / this.bar) * this.bar; // `from` est sur une mesure
    slides.forEach((slide, i) => {
      const start = at(i);
      const end = i + 1 < slides.length ? at(i + 1) - 0.4 : to;
      if (end > start) this.cards.push({ start, end, slide });
    });
  }

  /** Ce qu'il faut montrer à l'heure `time` du spectacle. */
  frame(time: number): StoryFrame {
    const card = this.cards.find((c) => time >= c.start && time < c.end)?.slide ?? null;
    const first = this.segments[0];
    if (time < first.start) {
      return { ...segmentFrame(first, first.start, this.bar), rocket: false, card, camera: "orbit", chapterTitle: false };
    }
    if (time >= this.outroStart) {
      const last = this.segments[this.segments.length - 1];
      return { ...segmentFrame(last, time, this.bar), rocket: true, card, camera: "orbit", verdict: false, chart: false };
    }
    const segment = this.segments.find((s) => time >= s.start && time < s.end) ?? first;
    return { ...segmentFrame(segment, time, this.bar), rocket: true, card };
  }
}
