/**
 * Les caméras : poursuite cinématique, caméra posée sur le pont, caméra libre (souris) ; et pour le mode démo,
 * un téléobjectif depuis la mer (la fusée tout en haut, minuscule, qui grandit) et une orbite lente autour de la
 * fusée posée (ou de la barge, sans fusée), un plan large pour les échecs ; pour le teaser, une contre-plongée depuis
 * le bord du pont et un travelling latéral à hauteur de la fusée. Toutes filment du même côté
 * (depuis le sud-ouest de la barge) : on peut couper de l'une à l'autre sans que la scène se retourne. Les arrêts pédagogiques ajoutent par-dessus
 * un cadrage serré (`focus`), atteint et quitté en douceur.
 * Coordonnées de Three.js (y vers le haut) ; `toWorld` convertit depuis la physique.
 */
import { MathUtils, PerspectiveCamera, Quaternion, Vector3 } from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";

export type CameraMode = "chase" | "deck" | "free" | "tele" | "orbit" | "wide" | "low" | "track";

/** Un cadrage fixe : position, point visé, focale (Three.js). */
export interface Shot {
  position: Vector3;
  target: Vector3;
  fov: number;
}

/** Physique (z vers le haut) → Three.js (y vers le haut) : la rotation de −90° autour de x du groupe physique. */
export function toWorld(v: Vector3, out = new Vector3()): Vector3 {
  return out.set(v.x, v.z, -v.y);
}

/** Inverse de `toWorld`. */
export function toPhysics(v: Vector3, out = new Vector3()): Vector3 {
  return out.set(v.x, -v.z, v.y);
}

export interface CameraTargets {
  /** Centre de la fusée, bas des pieds, centre du pont (Three.js). */
  rocket: Vector3;
  base: Vector3;
  deck: Vector3;
  /** Orientation de la barge (Three.js) : la caméra du pont la suit. */
  bargeQuaternion: Quaternion;
}

export class CameraRig {
  readonly camera = new PerspectiveCamera(38, window.innerWidth / window.innerHeight, 0.3, 40000);
  mode: CameraMode = "chase";
  private readonly controls: OrbitControls;
  private readonly lookAt = new Vector3();
  private distance = 60;
  private fov = 38;
  private shake = 0;
  private clock = 0;
  private orbitAngle = 3.9;
  private lastRocket = new Vector3();
  private initialized = false;
  /**
   * Part de la hauteur de l'image réellement visible (bandes noires du teaser : < 1). Chaque cadrage est calculé pour
   * l'image entière ; la focale s'élargit d'autant, pour que ce qu'il cadre tienne entre les bandes.
   */
  letterbox = 1;
  /** Rapprochement (1 : cadrage normal) : la focale se resserre d'autant, la caméra ne bouge pas. */
  zoom = 1;
  /** Teaser : caméra à l'épaule (petits mouvements lents, à la mesure de la focale) et horizon penché par plan. */
  cinematic = false;

  constructor(dom: HTMLElement) {
    this.controls = new OrbitControls(this.camera, dom);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.08;
    this.controls.enabled = false;
  }

  setMode(mode: CameraMode): void {
    this.mode = mode;
    this.controls.enabled = mode === "free";
    if (mode === "free") this.controls.target.copy(this.lastRocket);
  }

  /** Secousse (0 à 1), par exemple à l'allumage près du pont. */
  kick(amount: number): void {
    this.shake = Math.min(1, this.shake + amount);
  }

  /** Recadre immédiatement (changement de vol). */
  cut(): void {
    this.initialized = false;
  }

  update(dt: number, t: CameraTargets): void {
    this.clock += dt;
    const first = !this.initialized;
    this.initialized = true;
    const k = first ? 1 : 1 - Math.exp(-dt * 2.4);
    if (this.mode === "chase") this.chase(t, k);
    else if (this.mode === "deck") this.deck(t, k);
    else if (this.mode === "tele") this.tele(t, k);
    else if (this.mode === "orbit") this.orbit(t, k, dt);
    else if (this.mode === "wide") this.wide(t, k);
    else if (this.mode === "low") this.low(t, k);
    else if (this.mode === "track") this.track(t, k);
    else {
      if (first) {
        // caméra libre dès l'ouverture : on part du cadrage de la poursuite
        this.chase(t, 1);
        this.lastRocket.copy(t.rocket);
        this.controls.target.copy(t.rocket);
      }
      this.free(t);
    }
    this.lastRocket.copy(t.rocket);
    if (this.cinematic && this.mode !== "free") this.handheld();

    this.shake *= Math.exp(-dt * 3);
    if (this.shake > 0.002 && this.mode !== "free") {
      const a = this.shake * 0.25;
      const s = this.clock;
      this.camera.position.x += a * Math.sin(s * 37.1) * Math.sin(s * 13.3);
      this.camera.position.y += a * Math.sin(s * 41.7 + 1.3) * Math.sin(s * 11.9);
    }
  }

  /** Poursuite : vise entre la fusée et le pont, recule quand ils s'éloignent, tourne lentement. */
  private chase(t: CameraTargets, k: number): void {
    const gap = t.base.distanceTo(t.deck);
    const w = MathUtils.clamp(gap / 40, 0.15, 0.5);
    _target.copy(t.rocket).lerp(t.deck, w);
    _target.y += 1.5 - 0.08 * gap; // visée un peu basse : la barre de lecture masque le bas de l'image
    this.lookAt.lerp(_target, k);
    // recul pour que la fusée et le pont tiennent dans le champ vertical, avec de la marge
    const half = Math.tan(MathUtils.degToRad(this.fov / 2)) * Math.min(1, this.camera.aspect);
    const fit = (gap * (1 - w) * 1.3 + 12) / half;
    this.distance += (Math.max(34, fit) - this.distance) * k;
    const azimuth = MathUtils.degToRad(222 + 10 * Math.sin(this.clock * 0.07));
    const elevation = MathUtils.degToRad(5 + Math.min(8, gap * 0.06));
    const d = this.distance;
    this.camera.position.set(
      this.lookAt.x + d * Math.cos(elevation) * Math.cos(azimuth),
      Math.max(2.5, this.lookAt.y + d * Math.sin(elevation)),
      this.lookAt.z + d * Math.cos(elevation) * Math.sin(azimuth),
    );
    this.camera.lookAt(this.lookAt);
    this.setFov(38, k);
  }

  /** Pont : un coin de la barge, à hauteur d'homme, qui suit la fusée en zoomant. */
  private deck(t: CameraTargets, k: number): void {
    _offset.set(-6.6, 1.9, -6.6).applyQuaternion(t.bargeQuaternion);
    this.camera.position.copy(t.deck).add(_offset);
    this.lookAt.lerp(_target.copy(t.rocket).lerp(t.base, 0.25), k);
    this.camera.lookAt(this.lookAt);
    const distance = this.camera.position.distanceTo(t.rocket);
    this.setFov(MathUtils.clamp(MathUtils.radToDeg(2 * Math.atan(11 / distance)), 14, 70), k);
  }

  /**
   * Téléobjectif : posé au ras de l'eau à 140 m de la barge, focale longue qui garde la fusée cadrée serrée ;
   * de très loin, la fusée à 250 m paraît suspendue au-dessus de la barge minuscule.
   */
  private tele(t: CameraTargets, k: number): void {
    _offset.set(-105, 3.5, -92);
    this.camera.position.copy(t.deck).add(_offset);
    // visée serrée sur la fusée (elle va vite à cette focale), un peu vers la barge
    this.lookAt.lerp(_target.copy(t.rocket).lerp(t.deck, 0.1), Math.min(1, 3 * k));
    this.camera.lookAt(this.lookAt);
    const distance = this.camera.position.distanceTo(t.rocket);
    this.setFov(MathUtils.clamp(MathUtils.radToDeg(2 * Math.atan(19 / distance)), 7, 40), k);
  }

  /** Orbite lente (un tour en ~70 s) autour du bas de la fusée, ou du pont sans fusée. */
  private orbit(t: CameraTargets, k: number, dt: number): void {
    this.orbitAngle += dt * 0.09;
    _target.copy(t.base).lerp(t.deck, 0.3);
    _target.y += 3.5;
    this.lookAt.lerp(_target, k);
    const r = 24;
    this.camera.position.set(
      this.lookAt.x + r * Math.cos(this.orbitAngle),
      this.lookAt.y + 4.5,
      this.lookAt.z + r * Math.sin(this.orbitAngle),
    );
    this.camera.lookAt(this.lookAt.x, this.lookAt.y + 2.5, this.lookAt.z);
    this.setFov(34, k);
  }

  /** Plan large depuis la mer : la barge et ce qui se passe autour (explosion, chute à la mer). */
  private wide(t: CameraTargets, k: number): void {
    _offset.set(-62, 9, -54);
    this.camera.position.copy(t.deck).add(_offset);
    this.lookAt.lerp(_target.copy(t.rocket).lerp(t.deck, 0.6), k);
    this.camera.lookAt(this.lookAt);
    const distance = this.camera.position.distanceTo(this.lookAt);
    this.setFov(MathUtils.clamp(MathUtils.radToDeg(2 * Math.atan(26 / distance)), 12, 50), k);
  }

  /**
   * Contre-plongée : posée au ras du pont, au milieu d'un bord, grand angle vers le haut. Caméra immersive : la fusée,
   * petite dans le ciel, plonge sur nous, flamme en avant, puis se pose (ou explose, plein cadre) devant la caméra ; la
   * focale s'ouvre pour garder la fusée et le pont.
   */
  private low(t: CameraTargets, k: number): void {
    _offset.set(-5.5, 0.7, -7.2).applyQuaternion(t.bargeQuaternion);
    this.camera.position.copy(t.deck).add(_offset);
    this.lookAt.lerp(_target.copy(t.rocket).lerp(t.deck, 0.3), k);
    this.camera.lookAt(this.lookAt);
    const gap = t.rocket.distanceTo(t.deck);
    const distance = this.camera.position.distanceTo(this.lookAt);
    this.setFov(MathUtils.clamp(MathUtils.radToDeg(2 * Math.atan((0.7 * gap + 8) / distance)), 40, 80), k);
  }

  /**
   * Travelling : à 26 m sur le côté, un peu sous la fusée (on la regarde d'en bas), comme un avion qui l'accompagne en
   * tournant lentement autour d'elle ; il la suit avec un peu de retard (le mouvement se sent) et reste hors de l'eau.
   */
  private track(t: CameraTargets, k: number): void {
    const azimuth = MathUtils.degToRad(222 + 14 * Math.sin(this.clock * 0.22));
    _desired.set(t.rocket.x + 26 * Math.cos(azimuth), Math.max(2.5, t.rocket.y - 6), t.rocket.z + 26 * Math.sin(azimuth));
    this.camera.position.lerp(_desired, k);
    this.lookAt.lerp(t.rocket, Math.min(1, 3 * k));
    this.camera.lookAt(this.lookAt);
    this.setFov(36, k);
  }

  /**
   * À l'épaule : la visée bouge un peu, lentement (somme de sinus, sans hasard : l'export vidéo rend la même chose),
   * d'autant moins que la focale est longue ; la contre-plongée et le travelling penchent l'horizon.
   */
  private handheld(): void {
    const [amount, roll] = HANDHELD[this.mode] ?? [0.002, 0];
    const s = this.clock;
    this.camera.rotateY(amount * (0.6 * Math.sin(s * 0.9) + 0.3 * Math.sin(s * 2.3 + 1) + 0.1 * Math.sin(s * 5.1 + 2)));
    this.camera.rotateX(amount * (0.5 * Math.sin(s * 1.1 + 0.5) + 0.25 * Math.sin(s * 2.9 + 2) + 0.08 * Math.sin(s * 6.3)));
    this.camera.rotateZ(roll + amount * 0.5 * Math.sin(s * 0.7 + 3));
  }

  /**
   * Arrêt pédagogique : mélange le cadrage courant avec `shot` (poids 0 … 1, déjà adouci par l'appelant). À appeler
   * après `update`.
   */
  focus(shot: Shot, weight: number): void {
    if (weight <= 0) return;
    _from.copy(this.camera.position);
    this.camera.getWorldDirection(_dir);
    _aim.copy(_from).addScaledVector(_dir, Math.max(1, shot.target.distanceTo(_from)));
    this.camera.position.lerpVectors(_from, shot.position, weight);
    _aim.lerp(shot.target, weight);
    this.camera.lookAt(_aim);
    const fov = this.camera.fov + (shot.fov - this.camera.fov) * weight;
    this.camera.fov = fov; // le cadrage courant garde sa propre focale (this.fov) : il la reprend ensuite
    this.camera.updateProjectionMatrix();
  }

  /** Libre : la souris tourne autour de la fusée, qui reste au centre en se déplaçant. */
  private free(t: CameraTargets): void {
    _delta.copy(t.rocket).sub(this.lastRocket);
    this.camera.position.add(_delta);
    this.controls.target.add(_delta);
    this.controls.update();
    this.setFov(38, 1);
  }

  private setFov(fov: number, k: number): void {
    this.fov += (fov - this.fov) * k;
    const half = Math.tan(MathUtils.degToRad(this.fov / 2)) / (this.letterbox * this.zoom);
    const shown = MathUtils.radToDeg(2 * Math.atan(half));
    if (Math.abs(this.camera.fov - shown) > 1e-3) {
      this.camera.fov = shown;
      this.camera.updateProjectionMatrix();
    }
  }
}

const _target = new Vector3();
const _offset = new Vector3();
const _delta = new Vector3();
const _from = new Vector3();
const _dir = new Vector3();
const _aim = new Vector3();
const _desired = new Vector3();
/** Caméra à l'épaule, par cadrage : amplitude de la visée (rad) et horizon penché (rad). */
const HANDHELD: Partial<Record<CameraMode, [number, number]>> = {
  tele: [0.0012, 0],
  low: [0.006, -0.07],
  track: [0.004, 0.035],
  chase: [0.0025, 0],
};
