/**
 * La lecture : en bas au centre, le temps du vol et la frise (événements du vol, progression, barre de lecture qu'on
 * fait glisser) ; en haut à droite, les commandes de l'explorateur, ou l'étape en présentation. Démo et présentation
 * se pilotent au clavier : → espace Entrée Page suivante avancent d'une étape, ← Page précédente reculent
 * (télécommandes) ; S le son, M la musique, D change de mode, H masque l'interface.
 */
import type { Playback } from "../flight/playback";
import type { CameraMode } from "../scene/cameras";
import { el, setText } from "./dom";

const SPEEDS = [0.5, 1, 2, 4];
const CAMERAS: { mode: CameraMode; label: string }[] = [
  { mode: "chase", label: "Poursuite" },
  { mode: "deck", label: "Pont" },
  { mode: "free", label: "Libre" },
];

export interface ControlsHandlers {
  onCamera: (mode: CameraMode) => void;
  onFlightStep: (step: number) => void;
  onSound: (on: boolean) => void;
  onMusic: (on: boolean) => void;
  onMode: (mode: ViewMode) => void;
  /** Présentation : avancer d'un temps, reculer d'une étape, rejouer l'étape, ou passer à l'étape suivante. */
  onStep: (action: PresentAction) => void;
  /** Explorateur : afficher la trajectoire du vol. */
  onTrajectory: (on: boolean) => void;
}

/** « show » : la démo calée sur la musique ; « present » : l'orateur avance ; « explore » : chaque vol. */
export type ViewMode = "show" | "present" | "explore";
const MODES: { mode: ViewMode; label: string }[] = [
  { mode: "show", label: "Démo" },
  { mode: "present", label: "Présentation" },
  { mode: "explore", label: "Explorer" },
];

/** Un événement de la frise : instant (s), libellé ; `kind` colore le dernier (issue du vol). */
export interface MissionEvent {
  t: number;
  label: string;
  kind?: "good" | "bad";
}

export type PresentAction = "next" | "previous" | "replay" | "skip";

/** Présentation : touches de l'orateur (et des télécommandes, qui envoient ← → ou Page précédente / suivante). */
const PRESENT_KEYS: Record<string, PresentAction> = {
  ArrowRight: "next",
  ArrowDown: "next",
  PageDown: "next",
  " ": "next",
  Enter: "next",
  ArrowLeft: "previous",
  ArrowUp: "previous",
  PageUp: "previous",
  r: "replay",
};

const fmt = new Intl.NumberFormat("fr-FR", { maximumFractionDigits: 2 });
const f1 = new Intl.NumberFormat("fr-FR", { minimumFractionDigits: 1, maximumFractionDigits: 1 });

function button(parent: HTMLElement, label: string, title: string, className = "btn"): HTMLButtonElement {
  const b = document.createElement("button");
  b.className = className;
  b.innerHTML = label;
  b.title = title;
  parent.appendChild(b);
  return b;
}

const ICON_PLAY = `<svg viewBox="0 0 24 24" width="14" height="14"><path d="M7 4.5v15l13-7.5z" fill="currentColor"/></svg>`;
const ICON_PAUSE = `<svg viewBox="0 0 24 24" width="14" height="14"><path d="M6 4h4v16H6zM14 4h4v16h-4z" fill="currentColor"/></svg>`;
const ICON_RESTART = `<svg viewBox="0 0 24 24" width="14" height="14"><path d="M6 5h2v14H6zM9.5 12L19 5v14z" fill="currentColor"/></svg>`;

/** Temps depuis le départ du vol : « 12,4 s ». */
function flightTime(t: number): string {
  return `${f1.format(Math.max(0, Math.floor(t * 10) / 10))} s`;
}

export class Controls {
  /** Vrai : à la fin d'un vol, le suivant démarre tout seul. */
  chain = true;
  private readonly play: HTMLButtonElement;
  private readonly scrub: HTMLInputElement;
  private readonly clock: HTMLElement;
  private readonly status: HTMLElement;
  private readonly track: HTMLElement;
  private readonly markers: HTMLElement;
  private readonly speedButtons: HTMLButtonElement[];
  private readonly cameraButtons: HTMLButtonElement[];
  private readonly soundButton: HTMLButtonElement;
  private readonly modeButtons: HTMLButtonElement[];
  private readonly trajectoryButton: HTMLButtonElement;
  private trajectory = false;
  private sound = true;
  private music = true;
  mode: ViewMode = "show";
  private events: { event: MissionEvent; node: HTMLElement }[] = [];
  private span: [number, number] = [0, 1];
  private scrubbing = false;
  private showingPause: boolean | null = null;
  private progress = -1;

  constructor(
    root: HTMLElement,
    private readonly playback: Playback,
    private readonly handlers: ControlsHandlers,
  ) {
    // --- en haut à droite : l'étape (présentation) ou les commandes (explorateur)
    const top = document.createElement("section");
    top.className = "topbar";
    root.appendChild(top);
    // petit sélecteur de mode, discret (D le fait aussi au clavier)
    const modes = el("div", "tool-group mode-switch", top);
    this.modeButtons = MODES.map(({ mode, label }) => {
      const b = button(modes, label, "Démo sur la musique, présentation pas à pas, ou explorateur des vols (D)", "btn");
      b.onclick = () => {
        b.blur(); // sinon espace ou Entrée « recliquerait » le bouton au lieu d'avancer
        if (mode !== this.mode) this.setMode(mode);
      };
      return b;
    });
    this.status = el("div", "status present-only", top);

    const deck = el("div", "toolbar explore-only", top);
    const transport = el("div", "tool-group", deck);
    const restart = button(transport, ICON_RESTART, "Recommencer (R)", "btn icon");
    restart.onclick = () => this.playback.seek(-Infinity);
    this.play = button(transport, ICON_PAUSE, "Lecture / pause (espace)", "btn icon");
    this.play.onclick = () => this.playback.toggle();
    const speeds = el("div", "tool-group explore-only", deck);
    this.speedButtons = SPEEDS.map((s) => {
      const b = button(speeds, `${fmt.format(s)}×`, `Vitesse ${s}× (− +)`, "btn");
      b.onclick = () => this.setSpeed(s);
      return b;
    });
    const cams = el("div", "tool-group explore-only", deck);
    this.cameraButtons = CAMERAS.map(({ mode, label }, i) => {
      const b = button(cams, label, `Caméra ${label.toLowerCase()} (${i + 1})`, "btn");
      b.onclick = () => this.selectCamera(mode);
      return b;
    });
    const view = el("div", "tool-group explore-only", deck);
    this.trajectoryButton = button(view, "Trajectoire", "Trajectoire complète du vol (T)", "btn");
    this.trajectoryButton.onclick = () => this.toggleTrajectory();
    const audio = el("div", "tool-group", deck);
    this.soundButton = button(audio, "Son", "Son de la scène (S)", "btn active");
    this.soundButton.onclick = () => this.toggleSound();

    // --- en bas au centre : horloge et frise
    const timeline = document.createElement("section");
    timeline.className = "timeline";
    root.appendChild(timeline);
    this.clock = el("div", "clock", timeline, flightTime(0));
    this.track = el("div", "track", timeline);
    el("div", "track-line", this.track);
    el("div", "track-progress", this.track);
    this.markers = el("div", "markers", this.track);
    this.scrub = document.createElement("input");
    this.scrub.type = "range";
    this.scrub.min = "0";
    this.scrub.max = "1000";
    this.scrub.className = "scrub";
    this.scrub.setAttribute("aria-label", "Position dans le vol");
    this.scrub.oninput = () => {
      this.scrubbing = true;
      this.playback.seekProgress(Number(this.scrub.value) / 1000);
    };
    this.scrub.onchange = () => (this.scrubbing = false);
    this.track.appendChild(this.scrub);

    window.addEventListener("keydown", (e) => {
      if (e.target instanceof HTMLSelectElement || e.target instanceof HTMLInputElement) {
        if (e.key !== " ") return;
      }
      const index = SPEEDS.indexOf(this.playback.speed);
      // lettres sans distinction de casse ; les touches nommées (ArrowLeft…) restent telles quelles
      const key = e.key.length === 1 ? e.key.toLowerCase() : e.key;
      if (this.mode === "present" && key in PRESENT_KEYS) {
        e.preventDefault();
        const action = PRESENT_KEYS[key];
        handlers.onStep(action === "next" && e.shiftKey ? "skip" : action);
        return;
      }
      switch (key) {
        case " ":
          e.preventDefault();
          this.playback.toggle();
          break;
        case "r":
          this.playback.seek(-Infinity);
          this.playback.playing = true;
          break;
        case "ArrowLeft":
          this.playback.seek(this.playback.time - 2);
          break;
        case "ArrowRight":
          this.playback.seek(this.playback.time + 2);
          break;
        case "-":
          this.setSpeed(SPEEDS[Math.max(0, index - 1)]);
          break;
        case "+":
        case "=":
          this.setSpeed(SPEEDS[Math.min(SPEEDS.length - 1, index + 1)]);
          break;
        case "n":
          handlers.onFlightStep(1);
          break;
        case "p":
          handlers.onFlightStep(-1);
          break;
        case "h":
          document.body.classList.toggle("hide-ui");
          break;
        case "s":
          this.toggleSound();
          break;
        case "m":
          this.toggleMusic();
          break;
        case "t":
          this.toggleTrajectory();
          break;
        case "d": {
          const next = (MODES.findIndex((m) => m.mode === this.mode) + 1) % MODES.length;
          this.setMode(MODES[next].mode);
          break;
        }
        case "1":
        case "2":
        case "3": {
          this.selectCamera(CAMERAS[Number(e.key) - 1].mode);
          break;
        }
      }
    });
    this.setSpeed(1);
    this.selectCamera("chase");
  }

  /** Les événements du vol sur la frise, entre `start` et `end` (s). */
  setTimeline(events: MissionEvent[], start: number, end: number): void {
    this.span = [start, end];
    this.markers.replaceChildren();
    this.events = events
      .filter((e) => Number.isFinite(e.t) && e.t >= start && e.t <= end)
      .map((event, i, all) => {
        // libellés alternés au-dessus et au-dessous de la frise ; le premier calé à gauche, le dernier à droite
        const where = i % 2 ? " below" : "";
        const anchor = i === 0 ? " first" : i === all.length - 1 ? " last" : "";
        const node = el("div", `marker${event.kind ? ` ${event.kind}` : ""}${where}${anchor}`, this.markers);
        node.style.left = `${((event.t - start) / Math.max(end - start, 1e-6)) * 100}%`;
        el("div", "marker-dot", node);
        el("div", "marker-label", node, event.label);
        return { event, node };
      });
  }

  update(): void {
    const p = this.playback;
    const pause = p.playing && !p.finished;
    if (pause !== this.showingPause) this.play.innerHTML = (this.showingPause = pause) ? ICON_PAUSE : ICON_PLAY;
    const progress = Math.round(p.progress * 1000);
    if (progress !== this.progress) {
      this.progress = progress;
      if (!this.scrubbing) this.scrub.value = String(progress);
      this.track.style.setProperty("--progress", `${progress / 10}%`);
    }
    setText(this.clock, flightTime(p.time - this.span[0]));
    for (const { event, node } of this.events) node.classList.toggle("passed", p.time >= event.t);
  }

  setMode(mode: ViewMode): void {
    this.mode = mode;
    this.modeButtons.forEach((b, i) => b.classList.toggle("active", MODES[i].mode === mode));
    document.body.classList.toggle("story-mode", mode !== "explore");
    document.body.classList.toggle("show-mode", mode === "show");
    document.body.classList.toggle("present-mode", mode === "present");
    this.handlers.onMode(mode);
  }

  /** Présentation : l'étape en cours, en haut à droite (« Étape 3 / 15 »). */
  setStatus(text: string): void {
    setText(this.status, text);
  }


  private toggleTrajectory(): void {
    this.trajectory = !this.trajectory;
    this.trajectoryButton.classList.toggle("active", this.trajectory);
    this.handlers.onTrajectory(this.trajectory);
  }

  private toggleSound(): void {
    this.sound = !this.sound;
    this.soundButton.classList.toggle("active", this.sound);
    this.handlers.onSound(this.sound);
  }

  private toggleMusic(): void {
    this.music = !this.music;
    this.handlers.onMusic(this.music);
  }

  private setSpeed(speed: number): void {
    this.playback.speed = speed;
    this.speedButtons.forEach((b, i) => b.classList.toggle("active", SPEEDS[i] === speed));
  }

  selectCamera(mode: CameraMode): void {
    this.handlers.onCamera(mode);
    this.cameraButtons.forEach((b, i) => b.classList.toggle("active", CAMERAS[i].mode === mode));
  }
}
