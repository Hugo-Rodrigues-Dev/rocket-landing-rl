/**
 * Anime les pièces mobiles de la fusée selon le vol : jambes (charnière, vérin télescopique, pied),
 * moteur orientable. Tout est calculé dans le repère de la fusée, comme le décrit demo/README.md.
 */
import { MathUtils, Object3D, Quaternion, Vector3 } from "three";
import type { FlightState } from "../flight/flight";
import type { Rig, RigLeg, Vec3 } from "./rig";

const GIMBAL_MAX = (10 * Math.PI) / 180;
const Z = new Vector3(0, 0, 1);

const v3 = (v: Vec3) => new Vector3(v[0], v[1], v[2]);

/** Une pièce et sa pose au repos, relative à la racine de la fusée. */
interface Part {
  node: Object3D;
  restPosition: Vector3;
  restQuaternion: Quaternion;
}

interface LegParts {
  rig: RigLeg;
  hinge: Vector3;
  axis: Vector3;
  tip: Vector3;
  foot: Vector3;
  pusherBody: Vector3;
  pusherLeg: Vector3;
  beam: Part | null;
  foot3d: Part | null;
  stages: (Part | null)[];
}

function part(root: Object3D, name: string): Part | null {
  const node = root.getObjectByName(name);
  if (!node) return null;
  return { node, restPosition: node.position.clone(), restQuaternion: node.quaternion.clone() };
}

/** Pose une pièce tournée de `q` autour du point `pivot` (repère de la fusée). */
function rotateAbout(p: Part, pivot: Vector3, q: Quaternion): void {
  p.node.position.copy(p.restPosition).sub(pivot).applyQuaternion(q).add(pivot);
  p.node.quaternion.copy(q).multiply(p.restQuaternion);
}

export class BoosterRig {
  readonly root: Object3D;
  readonly rig: Rig;
  /** Groupe placé à la sortie de la tuyère, orienté avec elle : la flamme part le long de son −z. */
  readonly exhaust = new Object3D();
  private readonly legs: LegParts[];
  private readonly engine: Part | null;
  private readonly pivot: Vector3;
  private readonly exitOffset: Vector3;
  private readonly gimbalQuaternion = new Quaternion();

  constructor(root: Object3D, rig: Rig) {
    this.root = root;
    this.rig = rig;
    this.pivot = v3(rig.engine.pivot);
    this.exitOffset = v3(rig.engine.exit).sub(this.pivot);
    this.engine = part(root, "engine_gimbal");
    this.legs = rig.legs.map((leg, i) => ({
      rig: leg,
      hinge: v3(leg.hinge),
      axis: v3(leg.axis).normalize(),
      tip: v3(leg.tip),
      foot: v3(leg.foot),
      pusherBody: v3(leg.pusher_body),
      pusherLeg: v3(leg.pusher_leg),
      beam: part(root, `leg${i + 1}_beam`),
      foot3d: part(root, `leg${i + 1}_foot`),
      stages: leg.stages.map((_, k) => part(root, `leg${i + 1}_pusher_s${k}`)),
    }));
    root.add(this.exhaust);
  }

  /** `deploy` : 0 jambes repliées, 1 déployées (posées sur les amortisseurs de la physique). */
  update(state: FlightState, deploy: number): void {
    this.updateEngine(state.gimbal[0], state.gimbal[1]);
    this.legs.forEach((leg, i) => this.updateLeg(leg, state.legs[i], deploy));
  }

  /** Position monde du pied `i` tel qu'il est affiché (replié en vol, déployé à l'approche). */
  footWorld(i: number, out: Vector3): Vector3 {
    const node = this.legs[i]?.foot3d?.node;
    return node ? node.getWorldPosition(out) : this.root.getWorldPosition(out);
  }

  /** Orientation actuelle de la tuyère, dans le repère de la fusée. */
  get gimbal(): Quaternion {
    return this.gimbalQuaternion;
  }

  private updateEngine(gx: number, gy: number): void {
    // Rx(gx)·Ry(gy), comme engine.py : la poussée vaut T · Rx·Ry·e_z
    const qx = _q1.setFromAxisAngle(_x.set(1, 0, 0), gx * GIMBAL_MAX);
    const qy = _q2.setFromAxisAngle(_y.set(0, 1, 0), gy * GIMBAL_MAX);
    this.gimbalQuaternion.copy(qx).multiply(qy);
    if (this.engine) rotateAbout(this.engine, this.pivot, this.gimbalQuaternion);
    this.exhaust.position.copy(this.exitOffset).applyQuaternion(this.gimbalQuaternion).add(this.pivot);
    this.exhaust.quaternion.copy(this.gimbalQuaternion);
  }

  private updateLeg(leg: LegParts, q: number, deploy: number): void {
    // le pied physique monte de −q (amortisseur vertical, axe −z de scene.xml)
    const foot = _foot.copy(leg.foot).setZ(leg.foot.z - q);
    const theta = beamAngle(leg, foot.z + (leg.tip.z - leg.foot.z));
    const angle = theta + (1 - deploy) * leg.rig.stowed_angle;
    const rotation = _rot.setFromAxisAngle(leg.axis, angle);

    if (leg.beam) rotateAbout(leg.beam, leg.hinge, rotation);

    if (leg.foot3d) {
      // Replié, le pied suit la jambe ; déployé, il est exactement sur le pied physique, à plat.
      const settle = MathUtils.smoothstep(deploy, 0.85, 1);
      const carried = _p1.copy(leg.foot).sub(leg.hinge).applyQuaternion(rotation).add(leg.hinge);
      const position = carried.lerp(foot, settle);
      const orientation = _q1.copy(rotation).slerp(_identity, settle);
      leg.foot3d.node.quaternion.copy(orientation).multiply(leg.foot3d.restQuaternion);
      leg.foot3d.node.position
        .copy(leg.foot3d.restPosition)
        .sub(leg.foot)
        .applyQuaternion(orientation)
        .add(position);
    }

    // Vérin : de son point fixe sur la fusée à son point d'attache sur la jambe (qui tourne avec elle).
    const end = _p2.copy(leg.pusherLeg).sub(leg.hinge).applyQuaternion(rotation).add(leg.hinge);
    const direction = _dir.copy(end).sub(leg.pusherBody);
    const length = direction.length();
    direction.divideScalar(length || 1);
    const aim = _q2.setFromUnitVectors(Z, direction);
    const n = leg.stages.length;
    leg.stages.forEach((stage, k) => {
      if (!stage) return;
      const l = leg.rig.stages[k].length;
      const offset = n > 1 ? (k * (length - l)) / (n - 1) : 0;
      stage.node.position.copy(leg.pusherBody).addScaledVector(direction, offset);
      stage.node.quaternion.copy(aim);
    });
  }
}

/**
 * Angle θ autour de l'axe de la charnière tel que le bout de la jambe tourné ait la hauteur `targetZ`.
 * Rodrigues : z(θ) = A cos θ + B sin θ + C ; on garde la solution la plus proche de 0.
 */
function beamAngle(leg: LegParts, targetZ: number): number {
  const r = _p1.copy(leg.tip).sub(leg.hinge);
  const a = leg.axis;
  const ar = a.dot(r);
  const A = r.z - a.z * ar;
  const B = _p2.crossVectors(a, r).z;
  const C = a.z * ar;
  const R = Math.hypot(A, B);
  if (R < 1e-9) return 0;
  const phi = Math.atan2(B, A);
  const delta = Math.acos(Math.min(1, Math.max(-1, (targetZ - leg.hinge.z - C) / R)));
  const s1 = wrap(phi + delta);
  const s2 = wrap(phi - delta);
  return Math.abs(s1) < Math.abs(s2) ? s1 : s2;
}

const wrap = (a: number) => Math.atan2(Math.sin(a), Math.cos(a));

const _identity = new Quaternion();
const _q1 = new Quaternion();
const _q2 = new Quaternion();
const _rot = new Quaternion();
const _x = new Vector3();
const _y = new Vector3();
const _foot = new Vector3();
const _p1 = new Vector3();
const _p2 = new Vector3();
const _dir = new Vector3();
