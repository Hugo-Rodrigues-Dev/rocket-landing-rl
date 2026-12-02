/**
 * Les trois caméras : poursuite cinématique, caméra posée sur le pont, caméra libre (souris).
 * Coordonnées de Three.js (y vers le haut) ; `toWorld` convertit depuis la physique.
 */
import { MathUtils, PerspectiveCamera, Quaternion, Vector3 } from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";

export type CameraMode = "chase" | "deck" | "free";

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
  private lastRocket = new Vector3();
  private initialized = false;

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
    if (Math.abs(this.camera.fov - this.fov) > 1e-3) {
      this.camera.fov = this.fov;
      this.camera.updateProjectionMatrix();
    }
  }
}

const _target = new Vector3();
const _offset = new Vector3();
const _delta = new Vector3();
