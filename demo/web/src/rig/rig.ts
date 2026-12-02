/**
 * Le gréement et la géométrie de la scène (rig.json, écrit par demo/blender/build_models.py) : pivots, charnières et
 * tuyères RCS de la fusée (repère de la fusée), dimensions du pont et projecteurs de la barge (repère de la barge).
 * C'est la seule source de ces valeurs côté visualiseur.
 */
import { fetchJson } from "../util/fetchJson";

export type Vec3 = [number, number, number];

export interface RigStage {
  length: number;
  radius?: number;
}

export interface RigLeg {
  hinge: Vec3;
  axis: Vec3;
  tip: Vec3;
  foot: Vec3;
  pusher_body: Vec3;
  pusher_leg: Vec3;
  /** Rotation (même axe) de la position déployée à la position repliée (rad). */
  stowed_angle: number;
  stages: RigStage[];
}

export interface RigNozzle {
  pos: Vec3;
  /** Sens d'éjection du gaz. */
  dir: Vec3;
  /** Poids de la tuyère sur la commande (rcs_x, rcs_y, rcs_z). */
  w: Vec3;
}

export interface RigLamp {
  /** Devant la lentille du projecteur. */
  position: Vec3;
  target: Vec3;
}

export interface RigBarge {
  /** Surface du pont (z, repère de la barge). */
  deck_top: number;
  /** Demi-côté du pont : au-delà, c'est la mer pour l'environnement. */
  deck_half: number;
  /** Demi-côté de la coque (pont et liston). */
  hull_half: number;
  lamps: RigLamp[];
}

export interface Rig {
  /** Bas des pieds dans le repère de la fusée (site « base » de scene.xml) : altitude 0 = posée. */
  base_offset: number;
  engine: { pivot: Vec3; exit: Vec3; exit_radius: number };
  legs: RigLeg[];
  rcs: RigNozzle[];
  barge: RigBarge;
}

export function loadRig(url: string): Promise<Rig> {
  return fetchJson<Rig>(url, "rig");
}
