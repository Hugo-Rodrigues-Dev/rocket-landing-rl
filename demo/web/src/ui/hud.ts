/**
 * Le tableau de bord, dans l'esprit des retransmissions d'atterrissage : texte blanc sur un dégradé sombre, filets
 * fins, chiffres condensés, jauges en arc. Aucun logo ni marque.
 *
 *   haut gauche   mission, vol, sélecteur
 *   bas gauche    ÉTAGE 1 : jauges vitesse et altitude, vitesses verticale et horizontale
 *   bas droite    MOTEUR : jauges poussée et carburant, tuyère, RCS, allumages
 *   centre        issue du vol, à la fin
 * L'horloge T+ et la frise de mission sont dans la barre de lecture (controls.ts).
 */
import { FlightState, type Flight, type FlightIndexEntry, type Outcome } from "../flight/flight";
import { el, setText } from "./dom";

const OUTCOMES: Record<Outcome, { label: string; good: boolean }> = {
  landed: { label: "POSÉE", good: true },
  hard_landing: { label: "ATTERRISSAGE DUR", good: false },
  crash: { label: "CRASH", good: false },
  water: { label: "À L'EAU", good: false },
  out_of_bounds: { label: "HORS ZONE", good: false },
  timeout: { label: "TEMPS ÉCOULÉ", good: false },
};

const f1 = new Intl.NumberFormat("fr-FR", { minimumFractionDigits: 1, maximumFractionDigits: 1 });
const f2 = new Intl.NumberFormat("fr-FR", { minimumFractionDigits: 2, maximumFractionDigits: 2 });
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
  readonly flightSelect: HTMLSelectElement;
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
  private readonly banner: HTMLElement;
  private readonly bannerTitle: HTMLElement;
  private readonly bannerDetails: HTMLElement;
  private flight: Flight | null = null;
  private fuelStart = 50;
  private lit = false;
  private altitudeStart = 120;

  constructor(root: HTMLElement) {
    el("div", "shade-top", root);
    el("div", "shade-bottom", root);

    const mission = el("section", "mission", root);
    el("div", "kicker", mission, "RL-01 · Atterrissage autonome");
    this.title = el("h1", "mission-title", mission, "Chargement…");
    this.subtitle = el("div", "mission-sub", mission);
    this.flightSelect = el("select", "flight-select", mission);
    this.flightSelect.setAttribute("aria-label", "Vol");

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

    this.banner = el("section", "banner", root);
    el("div", "banner-rule", this.banner);
    this.bannerTitle = el("div", "banner-title", this.banner);
    this.bannerDetails = el("div", "banner-details", this.banner);
    el("div", "banner-rule", this.banner);
  }

  setFlights(entries: FlightIndexEntry[]): void {
    this.flightSelect.replaceChildren(
      ...entries.map((e, i) => {
        const option = document.createElement("option");
        option.value = String(i);
        option.textContent = `Vol ${e.seed} · phase ${e.phase} · ${outcomeOf(e.outcome).label.toLowerCase()}`;
        return option;
      }),
    );
  }

  setFlight(flight: Flight, index: number): void {
    this.flight = flight;
    this.flightSelect.value = String(index);
    this.title.textContent = `Vol ${flight.seed}`;
    this.subtitle.textContent = `Phase ${flight.phase} · ${flight.policy} · graine ${flight.seed}`;
    const first = flight.sample(flight.start, _state);
    this.fuelStart = Math.max(1, first.fuel);
    this.altitudeStart = Math.max(20, first.altitude);
    const r = flight.result;
    const outcome = outcomeOf(r.outcome);
    this.bannerTitle.textContent = outcome.label;
    this.banner.classList.toggle("good", outcome.good);
    const details: string[] = [];
    if (r.distance_to_center !== undefined) details.push(`${f2.format(r.distance_to_center)} m du centre`);
    if (r.impact_speed !== undefined) details.push(`contact ${f1.format(Math.abs(r.impact_speed))} m/s`);
    if (r.fuel_remaining !== undefined) details.push(`${f1.format(r.fuel_remaining)} kg restants`);
    this.bannerDetails.textContent = details.join("   ·   ");
    this.showOutcome(false);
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
    this.fuel.set(state.fuel / this.fuelStart, f1.format(state.fuel));

    // tuyère : rotation autour de x (gimbal_x) et de y (gimbal_y), ±10° ; transformations seulement (pas de mise en page)
    this.gimbalDot.style.transform = `translate(${state.gimbal[1] * 18}px, ${state.gimbal[0] * 18}px)`;
    if (lit !== this.lit) this.gimbalDot.classList.toggle("lit", (this.lit = lit));
    for (let i = 0; i < 3; i++) this.rcsBars[i].style.transform = `scaleY(${state.rcs[i]})`;
    const n = this.flight ? this.flight.ignitionsUntil(state.t) : 0;
    setText(this.ignitions, String(n).padStart(2, "0"));
  }
}

const _state = new FlightState();
