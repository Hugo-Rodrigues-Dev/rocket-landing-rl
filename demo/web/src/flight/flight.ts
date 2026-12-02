/**
 * Un vol enregistré par demo/export/export_flights.py : échantillons à 100 Hz, repère MuJoCo (z vers le haut).
 * On interpole entre deux échantillons (linéaire, sphérique pour les quaternions) pour un rendu fluide.
 */
import { Quaternion, Vector3 } from "three";
import { fetchJson } from "../util/fetchJson";

export type Outcome = "landed" | "hard_landing" | "crash" | "water" | "out_of_bounds" | "timeout";

export interface FlightResult {
  outcome?: Outcome;
  distance_to_center?: number;
  fuel_remaining?: number;
  ignitions?: number;
  impact_speed?: number;
  impact_tilt_deg?: number;
}

export interface FlightIndexEntry extends FlightResult {
  file: string;
  seed: number;
  phase: number;
  policy: string;
}

interface FlightFile {
  seed: number;
  phase: number;
  policy: string;
  rate: number;
  fields: string[];
  result: FlightResult;
  samples: number[][];
}

/** État interpolé à un instant donné. Les vecteurs sont réutilisés d'un appel à l'autre. */
export class FlightState {
  t = 0;
  readonly position = new Vector3();
  readonly quaternion = new Quaternion();
  readonly bargePosition = new Vector3();
  readonly bargeQuaternion = new Quaternion();
  /** Amortisseurs : 0 détendu, −0,3 m comprimé. */
  readonly legs = [0, 0, 0, 0];
  throttle = 0;
  readonly gimbal = [0, 0];
  readonly rcs = [0, 0, 0];
  fuel = 0;
  /** Hauteur du bas des pieds au-dessus du pont (m). */
  altitude = 0;
}

/** Ce que le vol doit savoir de la scène (rig.json) pour situer les pieds par rapport au pont. */
export interface SceneGeometry {
  /** Bas des pieds dans le repère de la fusée. */
  baseOffset: number;
  /** Surface du pont dans le repère de la barge. */
  deckTop: number;
}

/** Bas des pieds dans le repère de la physique : q · (0, 0, baseOffset) + p. `out` doit différer de `position`. */
export function basePoint(position: Vector3, quaternion: Quaternion, g: SceneGeometry, out: Vector3): Vector3 {
  return out.set(0, 0, g.baseOffset).applyQuaternion(quaternion).add(position);
}

/** Centre de la surface du pont dans le repère de la physique. `out` doit différer de `bargePosition`. */
export function deckPoint(bargePosition: Vector3, bargeQuaternion: Quaternion, g: SceneGeometry, out: Vector3): Vector3 {
  return out.set(0, 0, g.deckTop).applyQuaternion(bargeQuaternion).add(bargePosition);
}

const REQUIRED = [
  "t", "x", "y", "z", "qw", "qx", "qy", "qz", "bx", "by", "bz", "bqw", "bqx", "bqy", "bqz",
  "leg1", "leg2", "leg3", "leg4", "throttle", "gimbal_x", "gimbal_y", "rcs_x", "rcs_y", "rcs_z", "fuel",
] as const;
type Field = (typeof REQUIRED)[number];

export class Flight {
  readonly seed: number;
  readonly phase: number;
  readonly policy: string;
  readonly result: FlightResult;
  readonly rate: number;
  readonly count: number;
  readonly start: number;
  readonly end: number;
  /** Instant du premier contact d'un pied (fin du vol si aucun). */
  readonly contactTime: number;
  /** Instants des allumages du moteur (la commande passe d'éteint à allumé). */
  readonly ignitions: number[];
  private readonly columns: Record<Field, Float32Array>;
  private readonly altitudes: Float32Array;

  private constructor(
    file: FlightFile,
    private readonly geometry: SceneGeometry,
  ) {
    this.seed = file.seed;
    this.phase = file.phase;
    this.policy = file.policy;
    this.result = file.result;
    this.rate = file.rate;
    this.count = file.samples.length;
    const index = new Map(file.fields.map((name, i) => [name, i]));
    const columns = {} as Record<Field, Float32Array>;
    for (const name of REQUIRED) {
      const i = index.get(name);
      if (i === undefined) throw new Error(`colonne manquante dans le vol : ${name}`);
      columns[name] = Float32Array.from(file.samples, (row) => row[i]);
    }
    this.columns = columns;
    this.start = columns.t[0];
    this.end = columns.t[this.count - 1];
    this.altitudes = this.computeAltitudes();
    this.contactTime = this.findContact();
    this.ignitions = [];
    for (let i = 0; i < this.count; i++) {
      if (columns.throttle[i] > 0 && (i === 0 || columns.throttle[i - 1] <= 0)) this.ignitions.push(columns.t[i]);
    }
  }

  /** Nombre d'allumages jusqu'à l'instant t. */
  ignitionsUntil(t: number): number {
    let n = 0;
    while (n < this.ignitions.length && this.ignitions[n] <= t) n++;
    return n;
  }

  static async load(url: string, geometry: SceneGeometry): Promise<Flight> {
    return new Flight(await fetchJson<FlightFile>(url, "vol"), geometry);
  }

  /** Premier instant où le bas des pieds passe sous `height` mètres au-dessus du pont. */
  timeBelow(height: number): number {
    const i = this.altitudes.findIndex((h) => h < height);
    return i < 0 ? this.end : this.columns.t[i];
  }

  /** Remplit `out` avec l'état interpolé à l'instant t. */
  sample(t: number, out: FlightState): FlightState {
    const c = this.columns;
    const [i, f] = this.locate(t);
    const j = Math.min(i + 1, this.count - 1);
    const lerp = (col: Float32Array) => col[i] + (col[j] - col[i]) * f;
    out.t = t;
    out.position.set(lerp(c.x), lerp(c.y), lerp(c.z));
    out.quaternion.slerpQuaternions(
      _qa.set(c.qx[i], c.qy[i], c.qz[i], c.qw[i]),
      _qb.set(c.qx[j], c.qy[j], c.qz[j], c.qw[j]),
      f,
    );
    out.bargePosition.set(lerp(c.bx), lerp(c.by), lerp(c.bz));
    out.bargeQuaternion.slerpQuaternions(
      _qa.set(c.bqx[i], c.bqy[i], c.bqz[i], c.bqw[i]),
      _qb.set(c.bqx[j], c.bqy[j], c.bqz[j], c.bqw[j]),
      f,
    );
    out.legs[0] = lerp(c.leg1);
    out.legs[1] = lerp(c.leg2);
    out.legs[2] = lerp(c.leg3);
    out.legs[3] = lerp(c.leg4);
    out.throttle = lerp(c.throttle);
    out.gimbal[0] = lerp(c.gimbal_x);
    out.gimbal[1] = lerp(c.gimbal_y);
    out.rcs[0] = lerp(c.rcs_x);
    out.rcs[1] = lerp(c.rcs_y);
    out.rcs[2] = lerp(c.rcs_z);
    out.fuel = lerp(c.fuel);
    out.altitude = this.altitudes[i] + (this.altitudes[j] - this.altitudes[i]) * f;
    return out;
  }

  /** Vitesse de l'origine de la fusée (m/s), par différence centrée sur ±40 ms. */
  velocity(t: number, out: Vector3): Vector3 {
    const c = this.columns;
    const [i] = this.locate(t);
    const a = Math.max(0, i - 4);
    const b = Math.min(this.count - 1, i + 4);
    if (b === a) return out.set(0, 0, 0);
    const dt = c.t[b] - c.t[a];
    return out.set((c.x[b] - c.x[a]) / dt, (c.y[b] - c.y[a]) / dt, (c.z[b] - c.z[a]) / dt);
  }

  private locate(t: number): [number, number] {
    const u = Math.min(Math.max((t - this.start) * this.rate, 0), this.count - 1);
    const i = Math.min(Math.floor(u), this.count - 1);
    return [i, u - i];
  }

  private computeAltitudes(): Float32Array {
    const c = this.columns;
    const out = new Float32Array(this.count);
    for (let i = 0; i < this.count; i++) {
      _qa.set(c.qx[i], c.qy[i], c.qz[i], c.qw[i]);
      const base = basePoint(_va.set(c.x[i], c.y[i], c.z[i]), _qa, this.geometry, _vc);
      _qb.set(c.bqx[i], c.bqy[i], c.bqz[i], c.bqw[i]);
      out[i] = base.z - deckPoint(_vb.set(c.bx[i], c.by[i], c.bz[i]), _qb, this.geometry, _vd).z;
    }
    return out;
  }

  private findContact(): number {
    const c = this.columns;
    for (let i = 0; i < this.count; i++) {
      // amortisseur comprimé au-delà de sa précharge, ou pieds au niveau du pont
      const squeezed = Math.min(c.leg1[i], c.leg2[i], c.leg3[i], c.leg4[i]) < -0.005;
      if (squeezed || this.altitudes[i] < 0.02) return c.t[i];
    }
    return this.end;
  }
}

const _qa = new Quaternion();
const _qb = new Quaternion();
const _va = new Vector3();
const _vb = new Vector3();
const _vc = new Vector3();
const _vd = new Vector3();

export function loadFlightIndex(url: string): Promise<FlightIndexEntry[]> {
  return fetchJson<FlightIndexEntry[]>(url, "index des vols");
}
