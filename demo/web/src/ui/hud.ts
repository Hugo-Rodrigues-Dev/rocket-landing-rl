/**
 * Le tableau de bord, dans l'esprit des retransmissions d'atterrissage : texte blanc sur un dégradé sombre, filets
 * fins, chiffres condensés, jauges en arc. Aucun logo ni marque.
 *
 *   haut gauche   mission, vol, sélecteur
 *   bas gauche    ÉTAGE 1 : jauges vitesse et altitude, vitesses verticale et horizontale
 *   bas droite    MOTEUR : jauges poussée et carburant, tuyère, RCS, allumages
 *   centre        issue du vol, à la fin ; cartons de la démo et de la présentation
 *   gauche        panneau de la présentation              droite   graphique d'évolution du chapitre
 *   haut          sections de la présentation
 * L'horloge T+ et la frise de mission sont dans la barre de lecture (controls.ts).
 */
import { FlightState, type Flight, type Outcome } from "../flight/flight";
import type { Segment } from "../show/show";
import { SECTIONS, verdict, type Chapter, type Chart, type Panel, type Slide } from "../story/story";
import { el, setText } from "./dom";

const OUTCOMES: Record<Outcome, { label: string; good: boolean }> = {
  landed: { label: "POSÉE", good: true },
  hard_landing: { label: "TROP BRUTAL", good: false },
  crash: { label: "ÉCRASÉE", good: false },
  water: { label: "À LA MER", good: false },
  out_of_bounds: { label: "PERDUE", good: false },
  timeout: { label: "TEMPS ÉCOULÉ", good: false },
};
const KICKER = "RL-01 · Atterrissage autonome";

const f1 = new Intl.NumberFormat("fr-FR", { minimumFractionDigits: 1, maximumFractionDigits: 1 });
const f0 = new Intl.NumberFormat("fr-FR", { maximumFractionDigits: 0 });
/** Pas de « −0,0 » : en dessous de la moitié du dernier chiffre affiché, on écrit 0. */
const signed = (v: number) => f1.format(Math.abs(v) < 0.05 ? 0 : v);

export function outcomeOf(outcome?: Outcome): { label: string; good: boolean } {
  return outcome ? OUTCOMES[outcome] : { label: "?", good: false };
}

const SVG = "http://www.w3.org/2000/svg";
const ARC = "M 21.7 78.3 A 40 40 0 1 1 78.3 78.3"; // 270°, ouverte en bas

/** Jauge en arc : piste fine, arc de valeur, graduations ; valeur et unité au centre, libellé dessous. */
class ArcGauge {
  private readonly arc: SVGPathElement;
  private readonly value: HTMLElement;
  private dash = "";
  private hot = false;

  constructor(parent: HTMLElement, label: string, unit: string, ticks = 9) {
    const wrap = el("div", "arc-gauge", parent);
    const svg = document.createElementNS(SVG, "svg");
    svg.setAttribute("viewBox", "0 0 100 100");
    const path = (cls: string) => {
      const p = document.createElementNS(SVG, "path");
      p.setAttribute("d", ARC);
      p.setAttribute("pathLength", "100");
      p.setAttribute("class", cls);
      svg.appendChild(p);
      return p;
    };
    path("arc-track");
    for (let i = 0; i < ticks; i++) {
      const a = ((135 + (270 * i) / (ticks - 1)) * Math.PI) / 180;
      const tick = document.createElementNS(SVG, "line");
      tick.setAttribute("x1", String(50 + 44 * Math.cos(a)));
      tick.setAttribute("y1", String(50 + 44 * Math.sin(a)));
      tick.setAttribute("x2", String(50 + 47 * Math.cos(a)));
      tick.setAttribute("y2", String(50 + 47 * Math.sin(a)));
      tick.setAttribute("class", "arc-tick");
      svg.appendChild(tick);
    }
    this.arc = path("arc-value");
    wrap.appendChild(svg);
    const center = el("div", "arc-center", wrap);
    this.value = el("div", "arc-number", center, "—");
    el("div", "arc-unit", center, unit);
    el("div", "arc-label", wrap, label);
  }

  /** `fraction` 0…1 remplit l'arc ; `text` s'affiche au centre. */
  set(fraction: number, text: string, hot = false): void {
    // rien n'est écrit dans le DOM si la jauge n'a pas bougé (au demi-pourcent près)
    const dash = `${Math.round(Math.min(1, Math.max(0, fraction)) * 200) / 2} 100`;
    if (dash !== this.dash) this.arc.style.strokeDasharray = this.dash = dash;
    if (hot !== this.hot) this.arc.classList.toggle("hot", (this.hot = hot));
    setText(this.value, text);
  }
}

/** Une ligne de télémétrie secondaire : libellé à gauche, valeur et unité à droite. */
function line(parent: HTMLElement, label: string, unit: string): HTMLElement {
  const row = el("div", "tm-line", parent);
  el("span", "tm-label", row, label);
  const value = el("span", "tm-value", row, "—");
  el("span", "tm-unit", row, unit);
  return value;
}

export class Hud {
  /** Bloc en haut à gauche : l'explorateur y ajoute ses listes de choix. */
  readonly mission: HTMLElement;
  private readonly title: HTMLElement;
  private readonly subtitle: HTMLElement;
  private readonly speed: ArcGauge;
  private readonly altitude: ArcGauge;
  private readonly vz: HTMLElement;
  private readonly vh: HTMLElement;
  private readonly throttle: ArcGauge;
  private readonly fuel: ArcGauge;
  private readonly gimbalDot: HTMLElement;
  private readonly rcsBars: HTMLElement[];
  private readonly ignitions: HTMLElement;
  private readonly kicker: HTMLElement;
  private readonly card: HTMLElement;
  private readonly cardTitle: HTMLElement;
  private readonly cardLines: HTMLElement;
  private readonly cardNumbers: HTMLElement;
  private shownCard: Slide | null = null;
  private readonly caption: HTMLElement;
  private readonly captionTitle: HTMLElement;
  private readonly captionLine: HTMLElement;
  private shownChapter: Chapter | null = null;
  private readonly panel: HTMLElement;
  private shownPanel: Panel | null = null;
  private readonly sections: HTMLElement[];
  private section = -2;
  private readonly chart: HTMLElement;
  private shownChart: Chart | null = null;
  private readonly banner: HTMLElement;
  private readonly bannerTitle: HTMLElement;
  private readonly bannerDetails: HTMLElement;
  private readonly bannerWhy: HTMLElement;
  private unlimitedFuel = false;
  private flight: Flight | null = null;
  private fuelStart = 50;
  private lit = false;
  private altitudeStart = 120;

  constructor(root: HTMLElement) {
    el("div", "shade-top", root);
    el("div", "shade-bottom", root);

    const mission = (this.mission = el("section", "mission", root));
    this.kicker = el("div", "kicker", mission, KICKER);
    this.title = el("h1", "mission-title", mission, "Chargement…");
    this.subtitle = el("div", "mission-sub", mission);

    const stage = el("section", "cluster stage", root);
    el("div", "cluster-title", stage, "Étage 1");
    const stageGauges = el("div", "gauges", stage);
    this.speed = new ArcGauge(stageGauges, "Vitesse", "m/s");
    this.altitude = new ArcGauge(stageGauges, "Altitude", "m");
    const stageLines = el("div", "tm-lines", stage);
    this.vz = line(stageLines, "V. verticale", "m/s");
    this.vh = line(stageLines, "V. horizontale", "m/s");

    const engine = el("section", "cluster engine", root);
    el("div", "cluster-title", engine, "Moteur");
    const engineGauges = el("div", "gauges", engine);
    this.throttle = new ArcGauge(engineGauges, "Poussée", "%");
    this.fuel = new ArcGauge(engineGauges, "Carburant", "kg");
    const actuators = el("div", "actuators", engine);
    const gimbal = el("div", "gimbal", actuators);
    const reticle = el("div", "reticle", gimbal);
    this.gimbalDot = el("div", "reticle-dot", reticle);
    el("div", "mini-label", gimbal, "Tuyère");
    const rcs = el("div", "rcs", actuators);
    const bars = el("div", "rcs-bars", rcs);
    this.rcsBars = ["x", "y", "z"].map((axis) => {
      const bar = el("div", "rcs-bar", bars);
      const fill = el("div", "rcs-fill", bar);
      el("span", "rcs-axis", bar, axis);
      return fill;
    });
    el("div", "mini-label", rcs, "RCS");
    const count = el("div", "ignitions", actuators);
    this.ignitions = el("div", "ignitions-value", count, "00");
    el("div", "mini-label", count, "Allumages");

    this.card = el("section", "card", root);
    el("div", "banner-rule", this.card);
    this.cardTitle = el("div", "card-title", this.card);
    this.cardLines = el("div", "card-lines", this.card);
    this.cardNumbers = el("div", "card-numbers", this.card);
    el("div", "banner-rule", this.card);

    this.caption = el("section", "caption", root);
    this.captionTitle = el("div", "caption-title", this.caption);
    this.captionLine = el("div", "caption-line", this.caption);

    this.panel = el("section", "panel", root);
    const bar = el("section", "sections present-only", root);
    this.sections = SECTIONS.map((name, i) => el("div", "section-tab", bar, `${i + 1} · ${name}`));
    this.chart = el("section", "chart", root);

    this.banner = el("section", "banner", root);
    el("div", "banner-rule", this.banner);
    this.bannerTitle = el("div", "banner-title", this.banner);
    this.bannerDetails = el("div", "banner-details", this.banner);
    this.bannerWhy = el("div", "banner-why", this.banner);
    el("div", "banner-rule", this.banner);
  }

  /** Explorateur : un vol, désigné par son scénario, son pilote et sa graine. */
  setFlight(flight: Flight, scenario: string, pilot: string): void {
    this.load(flight);
    this.kicker.textContent = `${KICKER} · ${scenario}`;
    this.title.textContent = pilot;
    this.subtitle.textContent = `Graine ${flight.seed} · ${flight.policy}`;
    this.bannerWhy.textContent = "";
  }

  /** Démo et présentation : un vol de l'histoire, désigné par son chapitre et son pilote. */
  setStoryFlight(segment: Segment): void {
    this.load(segment.flight);
    this.kicker.textContent = segment.chapter.kicker;
    this.title.textContent = segment.chapter.title;
    this.subtitle.textContent = segment.beat.pilot;
    this.bannerWhy.textContent = segment.beat.why;
  }

  private load(flight: Flight): void {
    this.flight = flight;
    const first = flight.sample(flight.start, _state);
    this.unlimitedFuel = first.fuel <= 0; // étapes sans carburant compté
    this.fuelStart = Math.max(1, first.fuel);
    this.altitudeStart = Math.max(20, first.altitude);
    const v = verdict(flight.result);
    this.bannerTitle.textContent = v.title;
    this.bannerDetails.textContent = v.detail;
    this.banner.classList.toggle("good", v.good);
    this.showOutcome(false);
  }

  /** Carton central (titre, lignes, grands chiffres), ou rien. */
  showCard(card: Slide | null): void {
    if (card === this.shownCard) return;
    this.shownCard = card;
    if (card) {
      this.cardTitle.textContent = card.title;
      this.cardLines.replaceChildren(...card.lines.map((line) => el("div", "card-line", undefined, line)));
      this.cardNumbers.replaceChildren(
        ...(card.numbers ?? []).map((n) => {
          const cell = el("div", "card-number");
          el("div", "card-number-value", cell, n.value);
          el("div", "card-number-label", cell, n.label);
          return cell;
        }),
      );
    }
    this.card.classList.toggle("visible", card !== null);
  }

  /** Grand titre du chapitre, en bas à gauche, au début de son premier vol. */
  showChapterTitle(chapter: Chapter | null): void {
    if (chapter) {
      this.shownChapter = chapter;
      setText(this.captionTitle, `${chapter.kicker} · ${chapter.title}`);
      setText(this.captionLine, chapter.summary);
    }
    this.caption.classList.toggle("visible", chapter !== null && chapter === this.shownChapter);
  }

  /** Présentation : panneau de texte structuré (titre, tableau, formules, points), ou rien. */
  showPanel(panel: Panel | null): void {
    if (panel && panel !== this.shownPanel) {
      this.shownPanel = panel;
      const parts: HTMLElement[] = [
        el("div", "panel-kicker", undefined, `${panel.section + 1} · ${SECTIONS[panel.section]}`),
        el("h2", "panel-title", undefined, panel.title),
      ];
      if (panel.lead) parts.push(el("p", "panel-lead", undefined, panel.lead));
      if (panel.table) {
        const table = el("table", "panel-table");
        const head = el("tr", "", el("thead", "", table));
        for (const h of panel.table.head) el("th", "", head, h);
        const body = el("tbody", "", table);
        for (const row of panel.table.rows) {
          const tr = el("tr", "", body);
          for (const cell of row) el("td", "", tr, cell);
        }
        parts.push(table);
      }
      if (panel.formulas) {
        const box = el("div", "panel-formulas");
        for (const f of panel.formulas) {
          const item = el("div", "panel-formula", box);
          item.innerHTML = f.math; // MathML écrit dans story.ts (contenu fixe, pas de saisie)
          if (f.note) el("div", "panel-formula-note", item, f.note);
        }
        parts.push(box);
      }
      if (panel.bullets) {
        const list = el("ul", "panel-bullets");
        for (const b of panel.bullets) el("li", "", list, b);
        parts.push(list);
      }
      if (panel.foot) parts.push(el("p", "panel-foot", undefined, panel.foot));
      this.panel.replaceChildren(...parts);
    }
    this.panel.classList.toggle("visible", panel !== null);
  }

  /** Présentation : la section en cours, en haut (−1 : aucune). */
  setSection(section: number): void {
    if (section === this.section) return;
    this.section = section;
    this.sections.forEach((tab, i) => {
      tab.classList.toggle("current", i === section);
      tab.classList.toggle("done", i < section);
    });
  }

  /** Graphique d'évolution : taux de réussite version après version, avec l'objectif. */
  showChart(chart: Chart | null): void {
    if (chart && chart !== this.shownChart) {
      this.shownChart = chart;
      const rows = chart.bars.map((b, i) => {
        const row = el("div", `chart-row${i === chart.bars.length - 1 ? " final" : ""}`);
        el("div", "chart-label", row, b.label);
        const track = el("div", "chart-track", row);
        const fill = el("div", "chart-fill", track);
        fill.style.setProperty("--value", `${b.value}%`);
        fill.style.transitionDelay = `${0.25 + i * 0.18}s`;
        const goal = el("div", "chart-goal", track); // l'objectif, trait vertical sur chaque barre
        goal.style.left = `${chart.threshold}%`;
        if (i === 0) el("div", "chart-goal-label", goal, chart.thresholdLabel);
        el("div", "chart-value", row, `${f1.format(b.value).replace(",0", "")} %`);
        return row;
      });
      this.chart.replaceChildren(el("div", "chart-title", undefined, chart.title), ...rows);
    }
    this.chart.classList.toggle("visible", chart !== null);
  }

  showOutcome(visible: boolean): void {
    this.banner.classList.toggle("visible", visible);
  }

  update(state: FlightState, vz: number, vh: number): void {
    const speed = Math.hypot(vz, vh);
    this.speed.set(speed / 20, f1.format(speed));
    const altitude = Math.max(0, state.altitude);
    this.altitude.set(altitude / this.altitudeStart, altitude < 10 ? f1.format(altitude) : f0.format(altitude));
    setText(this.vz, signed(vz));
    setText(this.vh, signed(vh));

    const throttle = state.throttle;
    const lit = throttle > 0.01;
    this.throttle.set(throttle, lit ? f0.format(throttle * 100) : "—", lit);
    if (this.unlimitedFuel) this.fuel.set(1, "∞");
    else this.fuel.set(state.fuel / this.fuelStart, f1.format(state.fuel));

    // tuyère : rotation autour de x (gimbal_x) et de y (gimbal_y), ±10° ; transformations seulement (pas de mise en page)
    this.gimbalDot.style.transform = `translate(${state.gimbal[1] * 18}px, ${state.gimbal[0] * 18}px)`;
    if (lit !== this.lit) this.gimbalDot.classList.toggle("lit", (this.lit = lit));
    for (let i = 0; i < 3; i++) this.rcsBars[i].style.transform = `scaleY(${state.rcs[i]})`;
    const n = this.flight ? this.flight.ignitionsUntil(state.t) : 0;
    setText(this.ignitions, String(n).padStart(2, "0"));
  }
}

const _state = new FlightState();
