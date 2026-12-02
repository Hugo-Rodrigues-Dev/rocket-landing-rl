/**
 * Annotations dans la scène 3D : des étiquettes accrochées à des points de la fusée ou de la barge (un point, un
 * trait, un texte), et des cotes entre deux points (« 10 m »). Recalculées à chaque image à partir de la caméra :
 * elles suivent les objets quand la caméra bouge.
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
  /** Côté du texte (par défaut : celui du point par rapport au centre de l'image). */
  side?: "left" | "right";
  /** Décalage vertical du texte (px). */
  dy?: number;
}

const SVG = "http://www.w3.org/2000/svg";
const REACH = 150; // px entre le point et le texte
const MARGIN = 24; // px : marge au bord de l'image

interface Drawn {
  label: Label;
  text: HTMLElement;
  path: SVGPathElement;
  dot: SVGCircleElement;
  /** Largeur du texte (px), mesurée une fois. */
  width: number;
}

export class Annotations {
  private readonly root: HTMLElement;
  private readonly svg: SVGSVGElement;
  private readonly title: HTMLElement;
  private readonly titleText: HTMLElement;
  private readonly titleLine: HTMLElement;
  private drawn: Drawn[] = [];
  private shown: Label[] | null = null;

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
        return { label, text, path, dot, width: 0 };
      });
      this.titleText.textContent = title;
      this.titleLine.textContent = line;
    }
    this.root.style.opacity = String(labels ? opacity : 0);
  }

  /** Place les étiquettes d'après la caméra. */
  update(camera: Camera, anchors: Anchors): void {
    if (!this.shown) return;
    camera.updateMatrixWorld(); // la caméra vient d'être déplacée : sa matrice n'est recalculée qu'au rendu
    const w = window.innerWidth;
    const h = window.innerHeight;
    const project = (v: Vector3): [number, number, boolean] => {
      _p.copy(v).project(camera);
      return [(_p.x * 0.5 + 0.5) * w, (-_p.y * 0.5 + 0.5) * h, _p.z < 1];
    };
    for (const d of this.drawn) {
      const [x, y, front] = project(anchors[d.label.at]);
      const visible = front;
      d.text.style.visibility = d.path.style.visibility = d.dot.style.visibility = visible ? "visible" : "hidden";
      if (!visible) continue;
      if (d.label.to) {
        const [x2, y2] = project(anchors[d.label.to]);
        // cote : trait et deux petites barres perpendiculaires
        const len = Math.hypot(x2 - x, y2 - y) || 1;
        const nx = (-(y2 - y) / len) * 7;
        const ny = ((x2 - x) / len) * 7;
        d.path.setAttribute(
          "d",
          `M${x},${y}L${x2},${y2}M${x - nx},${y - ny}L${x + nx},${y + ny}M${x2 - nx},${y2 - ny}L${x2 + nx},${y2 + ny}`,
        );
        const side = (d.label.side ?? "left") === "left" ? -1 : 1;
        d.text.style.transform = `translate(${(x + x2) / 2 + side * 16}px, ${(y + y2) / 2}px) translate(${side < 0 ? "-100%" : "0"}, -50%)`;
        continue;
      }
      const side = (d.label.side ?? (x < w / 2 ? "left" : "right")) === "left" ? -1 : 1;
      const tx = x + side * REACH;
      const ty = y + (d.label.dy ?? 0);
      d.dot.setAttribute("cx", String(x));
      d.dot.setAttribute("cy", String(y));
      // le texte reste dans l'image : s'il déborde, il passe de l'autre côté ou se colle au bord
      const width = (d.width ||= d.text.offsetWidth);
      let left = side < 0 ? tx - 8 - width : tx + 8;
      if (left < MARGIN || left + width > w - MARGIN) left = Math.min(w - MARGIN - width, Math.max(MARGIN, left));
      const top = Math.min(h - 120, Math.max(150, ty));
      d.path.setAttribute("d", `M${x},${y}L${tx - side * 40},${top}L${side < 0 ? left + width : left},${top}`);
      d.text.style.transform = `translate(${left}px, ${top}px) translate(0, -50%)`;
    }
  }
}

const _p = new Vector3();
