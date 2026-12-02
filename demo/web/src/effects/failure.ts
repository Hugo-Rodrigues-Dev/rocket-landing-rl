/**
 * Ce qui se passe après un échec. La simulation s'arrête au moment où l'épisode est jugé perdu ; l'image, elle,
 * montre la suite plausible pendant quelques secondes (AFTERMATH), sans prétendre qu'elle a été simulée :
 *
 * - « trop brutal » au-delà de 4 m/s, ou coque qui touche : explosion au contact ;
 * - « trop brutal » plus doux mais penché (plus de 8°) : la fusée bascule autour de son pied (tige qui tombe :
 *   θ'' = 3g/2L · sin θ), puis explose quand le corps heurte le pont ;
 * - « trop brutal » de peu, debout : rien de spectaculaire, les jambes encaissent ; seul le verdict le dit ;
 * - « à la mer » et « perdue » : la fusée continue sa trajectoire (chute libre, rotation qui se poursuit), gerbe
 *   d'eau au contact de la mer, puis elle coule.
 *
 * Tout dépend de l'instant du vol `t` : les poses se recalculent à n'importe quel instant (barre de lecture), les
 * particules sont émises quand `t` franchit les instants des événements.
 */
import { Color, Group, PointLight, Quaternion, Vector3 } from "three";
import { deckPoint, FlightState, type Flight, type SceneGeometry } from "../flight/flight";
import { Particles, puffTexture, type ParticleContext } from "./particles";

/** Secondes montrées après la fin d'un vol raté. */
export const AFTERMATH = 8;
const G = 9.81;
const LENGTH = 11.1; // m, des pieds au sommet
const TOPPLE_END = (78 * Math.PI) / 180; // le corps touche le pont
const STEP = 0.01;

type Plan =
  | { kind: "none" }
  | { kind: "explode"; at: number; where: Vector3 }
  | { kind: "topple"; at: number; pivot: Vector3; axis: Vector3; angles: Float32Array; where: Vector3 }
  | { kind: "fall"; at: number; v: Vector3; omega: Vector3; sinkAt: number };

export function failed(f: Flight): boolean {
  const o = f.result.outcome;
  return o !== undefined && o !== "landed" && o !== "timeout";
}

/** Durée à montrer après la fin du vol. */
export function aftermathOf(f: Flight): number {
  return failed(f) ? AFTERMATH : 0;
}

const FIRE = new Color(4.5, 1.6, 0.4);
const EMBER = new Color(2.6, 0.8, 0.2);
const SMOKE = new Color(0.16, 0.15, 0.14);
const SPRAY = new Color(1.3, 1.35, 1.4);

export class Failure {
  private plan: Plan = { kind: "none" };
  private end = 0;
  private readonly endState = { p: new Vector3(), q: new Quaternion() };
  private readonly fire: Particles;
  private readonly smoke: Particles;
  private readonly spray: Particles;
  private readonly light = new PointLight(0xff8a3c, 0, 260, 2);
  private readonly ctx: ParticleContext;
  private lastT = -Infinity;
  /** Vrai à l'image où l'explosion (ou la gerbe d'eau) a lieu : pour le son et la caméra. */
  exploded = false;
  splashed = false;

  constructor(
    physics: Group,
    private readonly geometry: SceneGeometry,
    deckHalf: number,
  ) {
    const texture = puffTexture();
    this.fire = new Particles({ max: 1200, texture, drag: 1.8, buoyancy: 4, additive: true });
    this.smoke = new Particles({ max: 1400, texture, drag: 0.5, buoyancy: 1.6 });
    this.spray = new Particles({ max: 900, texture, drag: 0.35, buoyancy: -G });
    physics.add(this.fire.mesh, this.smoke.mesh, this.spray.mesh, this.light);
    this.ctx = {
      deckPoint: new Vector3(),
      deckNormal: new Vector3(0, 0, 1),
      deckHalf,
      flamePoint: new Vector3(0, 0, -1000),
      flameLight: 0,
      camera: new Vector3(),
    };
  }

  /** Prépare la suite du vol `f` (rien s'il est réussi). */
  setFlight(f: Flight): void {
    this.end = f.end;
    this.clear();
    const s = f.sample(f.end, _state);
    this.endState.p.copy(s.position);
    this.endState.q.copy(s.quaternion);
    const r = f.result;
    if (!failed(f)) this.plan = { kind: "none" };
    else if (r.outcome === "crash" || (r.outcome === "hard_landing" && Math.abs(r.impact_speed ?? 0) > 4)) {
      // le feu part du pont, sous la fusée
      const where = new Vector3(0, 0, this.geometry.baseOffset + 1).applyQuaternion(s.quaternion).add(s.position);
      this.plan = { kind: "explode", at: f.end, where };
    } else if (r.outcome === "hard_landing" && (r.impact_tilt_deg ?? 0) > 8) this.plan = this.topple(s);
    else if (r.outcome === "hard_landing") this.plan = { kind: "none" };
    else this.plan = this.fall(f, s);
  }

  private topple(s: FlightState): Plan {
    const axisZ = _a.set(0, 0, 1).applyQuaternion(s.quaternion);
    const normal = _b.set(0, 0, 1).applyQuaternion(s.bargeQuaternion);
    let theta0 = axisZ.angleTo(normal);
    const lean = _c.copy(axisZ).addScaledVector(normal, -axisZ.dot(normal));
    if (lean.lengthSq() < 1e-6) lean.set(1, 0, 0);
    lean.normalize();
    theta0 = Math.max(theta0, (4 * Math.PI) / 180);
    const pivot = _d.set(0, 0, this.geometry.baseOffset).applyQuaternion(s.quaternion).add(s.position).addScaledVector(lean, 2);
    const axis = new Vector3().crossVectors(normal, lean).normalize();
    // tige qui tombe autour de son pied
    const angles: number[] = [0];
    let theta = theta0;
    let omega = 0;
    while (theta < TOPPLE_END && angles.length < AFTERMATH / STEP) {
      omega += ((3 * G) / (2 * LENGTH)) * Math.sin(theta) * STEP;
      theta += omega * STEP;
      angles.push(Math.min(theta, TOPPLE_END) - theta0);
    }
    const at = this.end + (angles.length - 1) * STEP;
    // l'explosion au milieu du corps couché
    const where = new Vector3().copy(s.position).sub(pivot).applyAxisAngle(axis, angles[angles.length - 1]).add(pivot);
    where.lerp(pivot, 0.3); // au ras du pont, vers le pied
    return { kind: "topple", at, pivot: pivot.clone(), axis, angles: new Float32Array(angles), where };
  }

  private fall(f: Flight, s: FlightState): Plan {
    const v = f.velocity(f.end, new Vector3());
    // vitesse de rotation à la fin : écart entre les deux dernières poses
    const before = f.sample(Math.max(f.start, f.end - 0.1), _state2).quaternion;
    const dq = _q.copy(s.quaternion).multiply(_q2.copy(before).invert());
    const angle = 2 * Math.acos(Math.min(1, Math.abs(dq.w)));
    const omega = new Vector3(dq.x, dq.y, dq.z);
    if (omega.lengthSq() > 1e-12) omega.normalize().multiplyScalar((Math.sign(dq.w) * angle) / 0.1);
    // instant où le milieu de la fusée atteint la mer : z(τ) = z0 + vz τ − g τ²/2 = 0
    const z0 = s.position.z;
    const tau = z0 <= 0 ? 0 : (v.z + Math.sqrt(v.z * v.z + 2 * G * z0)) / G;
    return { kind: "fall", at: f.end + tau, v, omega, sinkAt: f.end + tau };
  }

  /** La fusée est-elle encore là (pas désintégrée, pas coulée) à l'instant `t` ? */
  visibleAt(t: number): boolean {
    const p = this.plan;
    if (p.kind === "explode" || p.kind === "topple") return t < p.at + 0.06;
    if (p.kind === "fall") return t < p.sinkAt + 5;
    return true;
  }

  /** Après la fin du vol : remplace la pose de `state` par la suite de l'échec. */
  pose(t: number, state: FlightState): void {
    const p = this.plan;
    const tau = t - this.end;
    if (p.kind === "none" || tau <= 0) return;
    state.throttle = 0;
    state.rcs.fill(0);
    if (p.kind === "topple") {
      const i = Math.min(p.angles.length - 1, Math.floor(tau / STEP));
      const angle = p.angles[i];
      _q.setFromAxisAngle(p.axis, angle);
      state.position.copy(this.endState.p).sub(p.pivot).applyQuaternion(_q).add(p.pivot);
      state.quaternion.copy(_q).multiply(this.endState.q);
    } else if (p.kind === "fall") {
      const flying = Math.min(tau, p.at - this.end);
      state.position.copy(this.endState.p).addScaledVector(p.v, flying);
      state.position.z -= 0.5 * G * flying * flying;
      const spin = p.omega.length();
      if (spin > 1e-6) {
        _q.setFromAxisAngle(_a.copy(p.omega).divideScalar(spin), spin * Math.min(tau, p.at - this.end + 1.5 * (1 - Math.exp(-(tau - flying)))));
        state.quaternion.copy(_q).multiply(this.endState.q);
      }
      // dans l'eau : freinée d'un coup, puis elle coule
      const under = tau - flying;
      if (under > 0) {
        state.position.addScaledVector(p.v, 0.25 * (1 - Math.exp(-under * 4)));
        state.position.z -= 2.5 * (1 - Math.exp(-under * 1.5)) + 0.9 * under;
      }
    }
  }

  clear(): void {
    this.fire.clear();
    this.smoke.clear();
    this.spray.clear();
    this.light.intensity = 0;
    this.lastT = -Infinity;
  }

  /** `dt` : pas du vol ; `t` : instant du vol ; `camera` : position de la caméra (repère de la physique). */
  update(dt: number, t: number, state: FlightState, camera: Vector3, draw = true): void {
    const p = this.plan;
    this.exploded = false;
    this.splashed = false;
    const c = this.ctx;
    c.camera.copy(camera);
    c.deckNormal.set(0, 0, 1).applyQuaternion(state.bargeQuaternion);
    deckPoint(state.bargePosition, state.bargeQuaternion, this.geometry, c.deckPoint);
    if (p.kind !== "none" && dt > 0) {
      const crossed = (e: number) => this.lastT < e && t >= e && t - this.lastT < 0.5;
      if (p.kind === "explode" || p.kind === "topple") {
        if (crossed(p.at)) {
          this.exploded = true;
          this.burst(p.where);
        }
        const since = t - p.at;
        if (since > 0 && since < 6) this.burn(p.where, since, dt);
      } else if (crossed(p.at)) {
        this.splashed = true;
        this.splash(_a.set(state.position.x, state.position.y, 0));
      }
    }
    if (dt > 0) this.lastT = t;
    // lumière : éclair de l'explosion, puis le feu qui couve
    if (p.kind === "explode" || p.kind === "topple") {
      const since = t - p.at;
      this.light.position.copy(p.where).setZ(p.where.z + 3);
      this.light.intensity =
        since < 0 ? 0 : 60000 * Math.exp(-since * 3.5) + (since < 5 ? 2500 * (1 - since / 5) * (0.8 + 0.2 * Math.sin(t * 37)) : 0);
    } else this.light.intensity = 0;
    this.fire.update(dt, c, draw);
    this.smoke.update(dt, c, draw);
    this.spray.update(dt, c, draw);
  }

  /** Boule de feu : quelques centaines de sprites très lumineux projetés dans toutes les directions. */
  private burst(where: Vector3): void {
    for (let i = 0; i < 420; i++) {
      randomDirection(_v, 0.15).multiplyScalar(5 + 16 * Math.random() ** 0.7);
      _p.copy(where).addScaledVector(_v, 0.08);
      this.fire.emit(_p, _v, { size0: 2, size1: 7 + 5 * Math.random(), life: 1.1 + 0.8 * Math.random(), alpha: 0.5, color: FIRE });
    }
    // la fumée monte en colonne au-dessus du feu, sans envahir l'image
    for (let i = 0; i < 70; i++) {
      randomDirection(_v, 0.5).multiplyScalar(2 + 5 * Math.random());
      _p.copy(where).setZ(where.z + 2 + 3 * Math.random());
      this.smoke.emit(_p, _v, { size0: 4, size1: 14 + 6 * Math.random(), life: 7 + 3 * Math.random(), alpha: 0.45, color: SMOKE });
    }
  }

  /** Feu qui couve et colonne de fumée, de moins en moins. */
  private burn(where: Vector3, since: number, dt: number): void {
    const rate = Math.exp(-since * 0.6);
    const expected = 90 * rate * dt;
    const count = Math.floor(expected) + (Math.random() < expected % 1 ? 1 : 0);
    for (let k = 0; k < count; k++) {
      _p.set(where.x + (Math.random() - 0.5) * 6, where.y + (Math.random() - 0.5) * 6, where.z);
      this.fire.emit(_p, _v.set((Math.random() - 0.5) * 2, (Math.random() - 0.5) * 2, 2 + 3 * Math.random()), {
        size0: 1,
        size1: 3.5,
        life: 0.7,
        alpha: 0.9,
        color: EMBER,
      });
    }
    if (Math.random() < 40 * rate * dt) {
      _p.set(where.x + (Math.random() - 0.5) * 4, where.y + (Math.random() - 0.5) * 4, where.z + 1);
      this.smoke.emit(_p, _v.set(0, 0, 3 + 2 * Math.random()), { size0: 3, size1: 14, life: 8, alpha: 0.4, color: SMOKE });
    }
  }

  /** Gerbe d'eau : gouttes projetées qui retombent, et une brume qui s'étale. */
  private splash(where: Vector3): void {
    for (let i = 0; i < 520; i++) {
      const a = Math.random() * Math.PI * 2;
      const r = 0.5 + 2.5 * Math.random();
      _p.set(where.x + Math.cos(a) * r, where.y + Math.sin(a) * r, 0.2);
      _v.set(Math.cos(a) * (1 + 5 * Math.random()), Math.sin(a) * (1 + 5 * Math.random()), 6 + 16 * Math.random() ** 1.5);
      this.spray.emit(_p, _v, { size0: 0.5, size1: 1.8, life: 1.6 + Math.random(), alpha: 0.85, color: SPRAY });
    }
    for (let i = 0; i < 60; i++) {
      randomDirection(_v, 0.3).multiplyScalar(2 + 3 * Math.random());
      _p.copy(where).setZ(1.5);
      this.smoke.emit(_p, _v, { size0: 3, size1: 12, life: 4, alpha: 0.35, color: SPRAY });
    }
  }
}

/** Direction au hasard, orientée vers le haut (`up` : part de la composante verticale imposée). */
function randomDirection(out: Vector3, up: number): Vector3 {
  const z = up + (1 - up) * Math.random();
  const a = Math.random() * Math.PI * 2;
  const r = Math.sqrt(Math.max(0, 1 - z * z));
  return out.set(Math.cos(a) * r, Math.sin(a) * r, z);
}

const _state = new FlightState();
const _state2 = new FlightState();
const _a = new Vector3();
const _b = new Vector3();
const _c = new Vector3();
const _d = new Vector3();
const _p = new Vector3();
const _v = new Vector3();
const _q = new Quaternion();
const _q2 = new Quaternion();
