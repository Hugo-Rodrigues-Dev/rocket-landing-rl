/**
 * Explorateur : choisir un vol dans la bibliothèque (web/public/flights/library) par scénario, pilote et départ.
 * Chaque liste ne propose que ce qui existe pour les choix précédents ; N / P passent au départ suivant.
 */
import type { FlightIndexEntry } from "../flight/flight";
import { el } from "./dom";
import { outcomeOf } from "./hud";

export interface LibraryEntry extends FlightIndexEntry {
  /** final, etape2, etape1, hasard */
  pilot: string;
  /** phase0 … phase4, bonus2, bonus3 */
  scenario: string;
}

export const SCENARIOS: Record<string, string> = {
  phase0: "Phase 0 · barge immobile",
  phase1: "Phase 1 · barge qui dérive",
  phase2: "Phase 2 · carburant limité",
  phase3: "Phase 3 · vagues",
  phase4: "Phase 4 · vent et rafales",
  bonus2: "Bonus · départ de 200 à 300 m",
  bonus3: "Bonus · 200 à 300 m, avec vagues",
};

export const PILOTS: Record<string, string> = {
  final: "Modèle final",
  etape2: "Modèle de phase 2, version 1",
  etape1: "Modèle de phase 0",
  hasard: "Commandes au hasard",
};

export class Picker {
  private readonly scenario: HTMLSelectElement;
  private readonly pilot: HTMLSelectElement;
  private readonly seed: HTMLSelectElement;
  private current: LibraryEntry;

  constructor(
    parent: HTMLElement,
    private readonly entries: LibraryEntry[],
    private readonly onPick: (entry: LibraryEntry) => void,
  ) {
    const box = el("div", "picker explore-only", parent);
    const field = (label: string) => {
      const wrap = el("label", "picker-field", box);
      el("span", "picker-label", wrap, label);
      const select = el("select", "flight-select", wrap);
      select.setAttribute("aria-label", label);
      return select;
    };
    this.scenario = field("Scénario");
    this.pilot = field("Pilote");
    this.seed = field("Départ");
    this.current = entries[0];
    const scenarios = Object.keys(SCENARIOS).filter((s) => entries.some((e) => e.scenario === s));
    this.fill(this.scenario, scenarios.map((s) => [s, SCENARIOS[s]]));
    this.scenario.onchange = () => this.choose({ scenario: this.scenario.value });
    this.pilot.onchange = () => this.choose({ scenario: this.scenario.value, pilot: this.pilot.value });
    this.seed.onchange = () => this.pick(this.entries[Number(this.seed.value)]);
  }

  /** Premier vol qui correspond (scénario, puis pilote si possible, puis graine si possible). */
  find(scenario: string, pilot?: string, seed?: number): LibraryEntry {
    const inScenario = this.entries.filter((e) => e.scenario === scenario);
    const pool = inScenario.filter((e) => e.pilot === pilot);
    const list = pool.length ? pool : inScenario.filter((e) => e.pilot === inScenario[0]?.pilot);
    return list.find((e) => e.seed === seed) ?? list[0] ?? this.entries[0];
  }

  /** Départ suivant (+1) ou précédent (−1) pour le même scénario et le même pilote. */
  step(delta: number): void {
    const list = this.entries.filter((e) => e.scenario === this.current.scenario && e.pilot === this.current.pilot);
    const i = list.indexOf(this.current);
    this.pick(list[(i + delta + list.length) % list.length]);
  }

  pick(entry: LibraryEntry): void {
    this.current = entry;
    this.scenario.value = entry.scenario;
    const pilots = Object.keys(PILOTS).filter((p) => this.entries.some((e) => e.scenario === entry.scenario && e.pilot === p));
    this.fill(this.pilot, pilots.map((p) => [p, PILOTS[p]]));
    this.pilot.value = entry.pilot;
    const seeds = this.entries
      .map((e, i) => [e, i] as const)
      .filter(([e]) => e.scenario === entry.scenario && e.pilot === entry.pilot);
    this.fill(this.seed, seeds.map(([e, i]) => [String(i), `Graine ${e.seed} · ${outcomeOf(e.outcome).label.toLowerCase()}`]));
    this.seed.value = String(this.entries.indexOf(entry));
    this.onPick(entry);
  }

  private choose(c: { scenario: string; pilot?: string }): void {
    this.pick(this.find(c.scenario, c.pilot ?? this.current.pilot, this.current.seed));
  }

  private fill(select: HTMLSelectElement, options: [string, string][]): void {
    select.replaceChildren(
      ...options.map(([value, text]) => {
        const o = document.createElement("option");
        o.value = value;
        o.textContent = text;
        return o;
      }),
    );
  }
}
