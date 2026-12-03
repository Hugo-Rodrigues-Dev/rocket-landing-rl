/**
 * Annotations dans la scène 3D : des étiquettes accrochées à des points de la fusée ou de la barge (un point, un
 * trait, un texte), et des cotes entre deux points (« 10 m »). Recalculées à chaque image à partir de la caméra :
 * elles suivent les objets quand la caméra bouge.
 *
 * Mise en page : les étiquettes d'un même côté forment une colonne, juste à l'extérieur de l'objet montré (sa
 * silhouette, donnée par quelques points), rangées dans l'ordre vertical de leurs points et espacées pour ne jamais
 * se chevaucher. Les traits gardent ainsi l'ordre des textes et ne se croisent pas, et aucun texte ne couvre l'objet.
 * Une colonne qui sortirait de l'image passe de l'autre côté.
 */
import { Vector3, type Camera } from "three";
import { el } from "./dom";

/** Points remarquables, en coordonnées monde (main.ts les tient à jour). */
export type Anchor = "top" | "body" | "bodyBottom" | "base" | "nozzle" | "foot" | "rcs" | "deck" | "deckEdge" | "sea";
export type Anchors = Record<Anchor, Vector3>;

export interface Label {
  at: Anchor;
  text: string;
  /** Cote : un trait de `at` à `to`, le texte au milieu. */
  to?: Anchor;
  /** Côté du texte (par défaut : celui du point par rapport aux autres points de l'arrêt). */
  side?: "left" | "right";
}

const SVG = "http://www.w3.org/2000/svg";
const REACH = 70; // px au moins entre un point et les textes de sa colonne
const CLEAR = 36; // px entre la silhouette de l'objet et les textes
const TAIL = 28; // px : dernier segment horizontal du trait, avant le texte
const GAP = 12; // px entre deux textes d'une colonne
const MARGIN = 24; // px : marge au bord de l'image
const TOP = 150; // px : sous le titre de l'arrêt
const BOTTOM = 120; // px : au-dessus du bas de l'image

interface Drawn {
  label: Label;
  text: HTMLElement;
  path: SVGPathElement;
  dot: SVGCircleElement;
  /** Taille du texte (px), mesurée une fois. */
  width: number;
  height: number;
}

/** Une étiquette à placer, et son point à l'écran. */
interface Pin {
  d: Drawn;
  x: number;
  y: number;
}

type Side = "left" | "right";

export class Annotations {
  private readonly root: HTMLElement;
  private readonly svg: SVGSVGElement;
  private readonly title: HTMLElement;
  private readonly titleText: HTMLElement;
  private readonly titleLine: HTMLElement;
  private drawn: Drawn[] = [];
  private shown: Label[] | null = null;
  /** Silhouette de l'objet montré, à l'écran (px), marge comprise. */
  private outlineLeft = Infinity;
  private outlineRight = -Infinity;

  constructor(parent: HTMLElement) {
    this.root = el("section", "annotations", parent);
    this.svg = document.createElementNS(SVG, "svg");
    this.svg.setAttribute("class", "annotations-svg");
    this.root.appendChild(this.svg);
    this.title = el("div", "stop-title", this.root);
    this.titleText = el("div", "stop-title-text", this.title);
    this.titleLine = el("div", "stop-title-line", this.title);
  }

  /** Les étiquettes d'un arrêt (ou rien), leur titre, et leur opacité (0 … 1). */
  show(labels: Label[] | null, title = "", line = "", opacity = 1): void {
    if (labels !== this.shown) {
      this.shown = labels;
      for (const d of this.drawn) {
        d.text.remove();
        d.path.remove();
        d.dot.remove();
      }
      this.drawn = (labels ?? []).map((label) => {
        const path = document.createElementNS(SVG, "path");
        path.setAttribute("class", label.to ? "annotation-measure" : "annotation-line");
        const dot = document.createElementNS(SVG, "circle");
        dot.setAttribute("r", label.to ? "0" : "3.5");
        dot.setAttribute("class", "annotation-dot");
        this.svg.append(path, dot);
        const text = el("div", `annotation-text${label.to ? " measure" : ""}`, this.root, label.text);
        return { label, text, path, dot, width: 0, height: 0 };
      });
      this.titleText.textContent = title;
      this.titleLine.textContent = line;
    }
    this.root.style.opacity = String(labels ? opacity : 0);
  }

  /** Place les étiquettes d'après la caméra ; `outline` : quelques points de la silhouette de l'objet montré. */
  update(camera: Camera, anchors: Anchors, outline: Vector3[] = []): void {
    if (!this.shown) return;
    camera.updateMatrixWorld(); // la caméra vient d'être déplacée : sa matrice n'est recalculée qu'au rendu
    const w = window.innerWidth;
    const h = window.innerHeight;
    const project = (v: Vector3): [number, number, boolean] => {
      _p.copy(v).project(camera);
      return [(_p.x * 0.5 + 0.5) * w, (-_p.y * 0.5 + 0.5) * h, _p.z < 1];
    };
    const pins: Pin[] = [];
    for (const d of this.drawn) {
      const [x, y, front] = project(anchors[d.label.at]);
      d.text.style.visibility = d.path.style.visibility = d.dot.style.visibility = front ? "visible" : "hidden";
      if (!front) continue;
      if (d.label.to) this.placeMeasure(d, x, y, project(anchors[d.label.to]));
      else {
        d.width ||= d.text.offsetWidth;
        d.height ||= d.text.offsetHeight;
        pins.push({ d, x, y });
      }
    }
    if (!pins.length) return;
    // largeur de l'objet à l'écran : les textes se placent à l'extérieur
    this.outlineLeft = Infinity;
    this.outlineRight = -Infinity;
    for (const v of outline) {
      const [x, , front] = project(v);
      if (!front) continue;
      this.outlineLeft = Math.min(this.outlineLeft, x - CLEAR);
      this.outlineRight = Math.max(this.outlineRight, x + CLEAR);
    }

    // côtés : celui demandé, sinon celui du point par rapport au centre des points de l'arrêt
    const center = pins.reduce((sum, p) => sum + p.x, 0) / pins.length;
    const columns: Record<Side, Pin[]> = { left: [], right: [] };
    for (const p of pins) {
      const auto: Side = Math.abs(p.x - center) < 2 ? (p.x < w / 2 ? "left" : "right") : p.x < center ? "left" : "right";
      columns[p.d.label.side ?? auto].push(p);
    }
    // une colonne qui sortirait de l'image passe de l'autre côté (si l'autre côté a la place)
    for (const side of ["left", "right"] as const) {
      const other: Side = side === "left" ? "right" : "left";
      if (columns[side].length && !this.fits(columns[side], side, w) && this.fits(columns[side], other, w)) {
        columns[other].push(...columns[side]);
        columns[side] = [];
      }
    }
    this.placeColumn(columns.left, "left", w, h);
    this.placeColumn(columns.right, "right", w, h);
  }

  /** Bord intérieur de la colonne : à l'extérieur de ses points et de la silhouette de l'objet. */
  private edge(pins: Pin[], side: Side): number {
    return side === "left"
      ? Math.min(this.outlineLeft, ...pins.map((p) => p.x - REACH))
      : Math.max(this.outlineRight, ...pins.map((p) => p.x + REACH));
  }

  private fits(pins: Pin[], side: Side, w: number): boolean {
    const width = Math.max(...pins.map((p) => p.d.width));
    const edge = this.edge(pins, side);
    return side === "left" ? edge - width >= MARGIN : edge + width <= w - MARGIN;
  }

  /** Une colonne : textes rangés dans l'ordre vertical de leurs points, sans chevauchement, dans l'image. */
  private placeColumn(pins: Pin[], side: Side, w: number, h: number): void {
    if (!pins.length) return;
    const sign = side === "left" ? -1 : 1;
    const width = Math.max(...pins.map((p) => p.d.width));
    const raw = this.edge(pins, side);
    const edge = side === "left" ? Math.max(MARGIN + width, raw) : Math.min(w - MARGIN - width, raw);

    pins.sort((a, b) => a.y - b.y);
    // centres des textes : au plus près de leur point, poussés vers le bas pour ne pas se chevaucher…
    const centers: number[] = [];
    pins.forEach((p, i) => {
      const min = i ? centers[i - 1] + (pins[i - 1].d.height + p.d.height) / 2 + GAP : TOP + p.d.height / 2;
      centers.push(Math.max(p.y, min));
    });
    // … puis remontés d'un bloc s'ils dépassent en bas
    const last = pins.length - 1;
    const overflow = centers[last] + pins[last].d.height / 2 - (h - BOTTOM);
    if (overflow > 0) for (let i = 0; i < centers.length; i++) centers[i] -= overflow;

    pins.forEach((p, i) => {
      const ty = centers[i];
      const left = side === "left" ? edge - p.d.width : edge;
      p.d.dot.setAttribute("cx", String(p.x));
      p.d.dot.setAttribute("cy", String(p.y));
      p.d.path.setAttribute("d", `M${p.x},${p.y}L${edge - sign * TAIL},${ty}L${edge},${ty}`);
      p.d.text.style.transform = `translate(${left}px, ${ty}px) translate(0, -50%)`;
      p.d.text.classList.toggle("left", side === "left"); // le liseré du côté où arrive le trait
    });
  }

  /** Cote : trait entre deux points, deux petites barres perpendiculaires, le texte au milieu. */
  private placeMeasure(d: Drawn, x: number, y: number, [x2, y2]: [number, number, boolean]): void {
    const len = Math.hypot(x2 - x, y2 - y) || 1;
    const nx = (-(y2 - y) / len) * 7;
    const ny = ((x2 - x) / len) * 7;
    d.path.setAttribute(
      "d",
      `M${x},${y}L${x2},${y2}M${x - nx},${y - ny}L${x + nx},${y + ny}M${x2 - nx},${y2 - ny}L${x2 + nx},${y2 + ny}`,
    );
    const side = (d.label.side ?? "left") === "left" ? -1 : 1;
    d.text.style.transform = `translate(${(x + x2) / 2 + side * 36}px, ${(y + y2) / 2}px) translate(${side < 0 ? "-100%" : "0"}, -50%)`;
  }
}

const _p = new Vector3();
