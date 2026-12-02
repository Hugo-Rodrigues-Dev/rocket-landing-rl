/**
 * La lecture : en bas au centre, l'horloge T+ et la frise de mission (événements du vol, progression, et barre de
 * lecture qu'on fait glisser) ; en haut à droite, l'indicateur de rejeu et les commandes. Raccourcis clavier.
 */
import type { Playback } from "../flight/playback";
import type { CameraMode } from "../scene/cameras";
import { el, setText } from "./dom";

const SPEEDS = [0.25, 0.5, 1, 2, 4];
const CAMERAS: { mode: CameraMode; label: string }[] = [
  { mode: "chase", label: "Poursuite" },
  { mode: "deck", label: "Pont" },
  { mode: "free", label: "Libre" },
];

export interface ControlsHandlers {
  onCamera: (mode: CameraMode) => void;
  onFlightStep: (step: number) => void;
}

/** Un événement de la frise : instant (s), libellé ; `kind` colore le dernier (issue du vol). */
export interface MissionEvent {
  t: number;
  label: string;
  kind?: "good" | "bad";
}

const fmt = new Intl.NumberFormat("fr-FR", { maximumFractionDigits: 2 });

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

/** « T+ 00:00:12.4 » */
function missionClock(t: number): string {
  const sign = t < 0 ? "T−" : "T+";
  const a = Math.abs(t);
  const h = Math.floor(a / 3600);
  const m = Math.floor((a % 3600) / 60);
  const s = a % 60;
  const pad = (n: number) => String(n).padStart(2, "0");
  return `${sign} ${pad(h)}:${pad(m)}:${pad(Math.floor(s))}.${Math.floor((s % 1) * 10)}`;
}

export class Controls {
  /** Vrai : à la fin d'un vol, le suivant démarre tout seul. */
  chain = true;
  private readonly play: HTMLButtonElement;
  private readonly scrub: HTMLInputElement;
  private readonly clock: HTMLElement;
  private readonly speedLabel: HTMLElement;
  private readonly track: HTMLElement;
  private readonly markers: HTMLElement;
  private readonly speedButtons: HTMLButtonElement[];
  private readonly cameraButtons: HTMLButtonElement[];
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
    // --- en haut à droite : rejeu et commandes
    const top = document.createElement("section");
    top.className = "topbar";
    root.appendChild(top);
    const live = el("div", "replay", top);
    el("div", "replay-dot", live);
    this.speedLabel = el("div", "replay-text", live, "Rejeu");

    const deck = el("div", "toolbar", top);
    const transport = el("div", "tool-group", deck);
    const restart = button(transport, ICON_RESTART, "Recommencer (R)", "btn icon");
    restart.onclick = () => this.playback.seek(-Infinity);
    this.play = button(transport, ICON_PAUSE, "Lecture / pause (espace)", "btn icon");
    this.play.onclick = () => this.playback.toggle();
    const speeds = el("div", "tool-group", deck);
    this.speedButtons = SPEEDS.map((s) => {
      const b = button(speeds, `${fmt.format(s)}×`, `Vitesse ${s}× (− +)`, "btn");
      b.onclick = () => this.setSpeed(s);
      return b;
    });
    const cams = el("div", "tool-group", deck);
    this.cameraButtons = CAMERAS.map(({ mode, label }, i) => {
      const b = button(cams, label, `Caméra ${label.toLowerCase()} (${i + 1})`, "btn");
      b.onclick = () => this.selectCamera(mode);
      return b;
    });
    const chain = document.createElement("label");
    chain.className = "chain";
    chain.innerHTML = `<input type="checkbox" checked><span>Enchaîner</span>`;
    chain.title = "Passer au vol suivant à la fin";
    const box = chain.querySelector("input")!;
    box.onchange = () => (this.chain = box.checked);
    deck.appendChild(chain);

    // --- en bas au centre : horloge et frise
    const timeline = document.createElement("section");
    timeline.className = "timeline";
    root.appendChild(timeline);
    this.clock = el("div", "clock", timeline, "T+ 00:00:00.0");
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
      switch (e.key.length === 1 ? e.key.toLowerCase() : e.key) {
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
    setText(this.clock, missionClock(p.time - this.span[0]));
    for (const { event, node } of this.events) node.classList.toggle("passed", p.time >= event.t);
  }

  private setSpeed(speed: number): void {
    this.playback.speed = speed;
    this.speedButtons.forEach((b, i) => b.classList.toggle("active", SPEEDS[i] === speed));
    this.speedLabel.textContent = speed === 1 ? "Rejeu" : `Rejeu · ${fmt.format(speed)}×`;
  }

  selectCamera(mode: CameraMode): void {
    this.handlers.onCamera(mode);
    this.cameraButtons.forEach((b, i) => b.classList.toggle("active", CAMERAS[i].mode === mode));
  }
}
