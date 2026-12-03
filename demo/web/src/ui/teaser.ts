/**
 * Ce que le teaser (show/teaser.ts) pose sur l'image : bandes noires de cinéma, un éclair sur le drop, et ses textes,
 * chacun à sa place (mot frappé au centre, phrase sur le noir, titre de plan en bas à gauche, verdict, chiffre, titre
 * final). Les entrées sont des animations CSS (style.css), rejouées à chaque nouveau texte ; le chiffre compte jusqu'à
 * sa valeur, sur l'horloge du teaser (l'export vidéo image par image le rend à l'identique).
 */
import type { Caption } from "../show/teaser";
import { el, setText } from "./dom";

const KINDS: Caption["kind"][] = ["word", "line", "lower", "verdict", "numbers", "title"];
const COUNT = 1.4; // mesures pour que le chiffre atteigne sa valeur

interface Slot {
  node: HTMLElement;
  shown: Caption | null;
}

export class TeaserOverlay {
  private readonly flash: HTMLElement;
  private readonly slots = new Map<Caption["kind"], Slot>();
  private figure: HTMLElement | null = null;

  constructor(root: HTMLElement) {
    const layer = el("section", "teaser show-only", root);
    this.flash = el("div", "teaser-flash", layer);
    for (const kind of KINDS) this.slots.set(kind, { node: el("div", `teaser-slot teaser-${kind}`, layer), shown: null });
    el("div", "letterbox top", layer);
    el("div", "letterbox bottom", layer);
  }

  /** `bar` : position du teaser, en mesures (horloge du chiffre qui compte). */
  show(captions: Caption[], flash: number, bar: number): void {
    this.flash.style.opacity = flash.toFixed(3);
    for (const [kind, slot] of this.slots) {
      const caption = captions.find((c) => c.kind === kind) ?? null;
      if (caption === slot.shown) continue;
      slot.shown = caption;
      if (!caption) {
        slot.node.classList.remove("visible");
        continue;
      }
      this.fill(slot.node, caption);
      slot.node.classList.toggle("bad", !!caption.bad);
      // nouveau texte, même s'il en remplace un autre : son entrée repart du début
      slot.node.classList.remove("visible");
      void slot.node.offsetWidth;
      slot.node.classList.add("visible");
    }
    const numbers = this.slots.get("numbers")!.shown;
    if (numbers?.figure && this.figure) {
      const p = Math.min(1, Math.max(0, (bar - numbers.from) / COUNT));
      const value = numbers.figure.value * (1 - (1 - p) ** 3);
      setText(this.figure, `${value.toFixed(1).replace(".", ",")} %`);
    }
  }

  clear(): void {
    this.show([], 0, 0);
  }

  private fill(node: HTMLElement, c: Caption): void {
    node.replaceChildren();
    el("div", "teaser-text", node, c.text);
    if (c.kind === "title") el("div", "teaser-rule", node);
    if (c.sub) el("div", "teaser-sub", node, c.sub);
    if (c.foot) el("div", "teaser-foot", node, c.foot);
    if (c.figure) {
      const figure = el("div", "teaser-figure", node);
      this.figure = el("div", "teaser-figure-value", figure);
      el("div", "teaser-figure-label", figure, c.figure.label);
    }
  }
}
