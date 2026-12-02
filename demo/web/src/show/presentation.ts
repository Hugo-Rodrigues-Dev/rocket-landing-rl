/**
 * Le mode présentation : la soutenance, en sections numérotées (story/story.ts, PRESENTATION). L'orateur avance
 * (→, espace, télécommande) et recule (←).
 *
 * Une étape est un carton plein écran, un panneau (texte structuré à gauche, la scène 3D à droite) ou un vol. Un vol
 * se joue avec ses arrêts sur image jusqu'à quelques secondes après le contact, puis l'image reste sur la fin (orbite
 * lente) avec le verdict et, en fin de chapitre, le graphique, jusqu'à l'étape suivante.
 */
import type { Flight } from "../flight/flight";
import { PRESENTATION, type Panel, type PresentStep } from "../story/story";
import { holdAfter, leadOf, segmentFrame, storySegments, type Segment, type StoryFrame } from "./show";

const BAR = 2; // s : rythme du découpage de caméra, sans musique

export interface PresentFrame extends StoryFrame {
  panel: Panel | null;
  /** Section en cours (index dans SECTIONS), −1 pour la couverture. */
  section: number;
}

export class Presentation {
  readonly steps: PresentStep[] = PRESENTATION;
  private readonly segments: Segment[];

  constructor(flights: Flight[]) {
    this.segments = storySegments(flights);
    for (const s of this.segments) {
      s.start = 0;
      s.contact = leadOf(s);
      s.end = s.contact + holdAfter(s) + 2;
    }
  }

  /** Durée de lecture de l'étape `index` (s) ; au-delà, l'image reste sur la fin. */
  duration(index: number): number {
    const step = this.steps[index];
    return step.kind === "flight" ? this.segments[step.beat].end : 1;
  }

  /** Le vol joué par l'étape `index`, ou le vol voisin dont la scène sert de fond. */
  segmentOf(index: number): Segment {
    for (let d = 0; d < this.steps.length; d++) {
      for (const i of [index - d, index + d]) {
        const step = this.steps[i];
        if (step?.kind === "flight") return this.segments[step.beat];
      }
    }
    return this.segments[0];
  }

  /** Section de l'étape `index` (la dernière rencontrée), −1 avant la première. */
  sectionOf(index: number): number {
    for (let i = index; i >= 0; i--) {
      const step = this.steps[i];
      if (step.kind === "panel") return step.panel.section;
      if (step.kind === "flight") return step.section;
    }
    return -1;
  }

  /** Ce qu'il faut montrer à l'instant `time` de l'étape `index`. */
  frame(index: number, time: number): PresentFrame {
    const step = this.steps[index];
    const s = this.segmentOf(index);
    const section = this.sectionOf(index);
    if (step.kind === "flight") {
      const base = segmentFrame(s, time, BAR);
      // verdict et graphique restent affichés tant qu'on n'avance pas
      const free = base.stop === null;
      const chart = free && s.lastOfChapter && !!s.chapter.chart && time > s.contact + 2.5;
      return { ...base, rocket: true, card: null, verdict: free && time > s.contact + 1, chart, panel: null, section };
    }
    // carton ou panneau : avant les vols, la barge seule ; après, la fusée posée du vol voisin
    const after = !!step.after;
    const base = segmentFrame(s, after ? s.end : 0, BAR);
    return {
      ...base,
      rocket: after,
      card: step.kind === "slide" ? step.slide : null,
      panel: step.kind === "panel" ? step.panel : null,
      camera: "orbit",
      chapterTitle: false,
      verdict: false,
      chart: false,
      stop: null,
      section,
    };
  }
}
