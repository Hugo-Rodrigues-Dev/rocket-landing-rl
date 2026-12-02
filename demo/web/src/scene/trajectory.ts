/**
 * Explorateur : la trajectoire complète du vol, tracée dans la scène (bas des pieds, un point par 1/20 s). Orange
 * quand le moteur pousse, blanc quand il est éteint ; la partie déjà parcourue est plus lumineuse.
 */
import { BufferAttribute, BufferGeometry, Line, LineBasicMaterial, Object3D, Vector3 } from "three";
import { basePoint, FlightState, type Flight, type SceneGeometry } from "../flight/flight";

const STEP = 0.05; // s

export class Trajectory {
  private readonly line: Line;
  private times = new Float32Array(0);
  private base = new Float32Array(0);
  enabled = false;

  constructor(
    parent: Object3D,
    private readonly geometry: SceneGeometry,
  ) {
    this.line = new Line(new BufferGeometry(), new LineBasicMaterial({ vertexColors: true, transparent: true, depthWrite: false }));
    this.line.frustumCulled = false;
    this.line.visible = false;
    parent.add(this.line);
  }

  setFlight(f: Flight): void {
    const n = Math.max(2, Math.floor((f.end - f.start) / STEP) + 1);
    const positions = new Float32Array(n * 3);
    const colors = new Float32Array(n * 3);
    this.times = new Float32Array(n);
    const state = new FlightState();
    const p = new Vector3();
    for (let i = 0; i < n; i++) {
      const t = Math.min(f.end, f.start + i * STEP);
      f.sample(t, state);
      basePoint(state.position, state.quaternion, this.geometry, p);
      positions.set([p.x, p.y, p.z], i * 3);
      const lit = state.throttle > 0.01;
      colors.set(lit ? [1.0, 0.55, 0.2] : [0.75, 0.8, 0.85], i * 3);
      this.times[i] = t;
    }
    const g = this.line.geometry;
    g.setAttribute("position", new BufferAttribute(positions, 3));
    g.setAttribute("color", new BufferAttribute(colors, 3));
    this.base = colors.slice();
  }

  /** `t` : instant du vol ; la partie déjà parcourue est plus lumineuse. */
  update(t: number, visible: boolean): void {
    this.line.visible = visible && this.enabled && this.times.length > 0;
    if (!this.line.visible) return;
    const attr = this.line.geometry.getAttribute("color") as BufferAttribute;
    const c = attr.array as Float32Array;
    for (let i = 0; i < this.times.length; i++) {
      const k = this.times[i] <= t ? 1.6 : 0.45;
      c[i * 3] = this.base[i * 3] * k;
      c[i * 3 + 1] = this.base[i * 3 + 1] * k;
      c[i * 3 + 2] = this.base[i * 3 + 2] * k;
    }
    attr.needsUpdate = true;
  }
}
