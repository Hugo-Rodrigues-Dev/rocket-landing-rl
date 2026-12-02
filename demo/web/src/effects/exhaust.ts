/**
 * Tout ce que produit le moteur autour de la fusée : flamme, lueur sur le pont, fumée et vapeur, bouffées des RCS.
 * Calculs dans le repère de la physique (z vers le haut).
 */
import {
  AdditiveBlending,
  CircleGeometry,
  Color,
  Mesh,
  Quaternion,
  ShaderMaterial,
  Vector3,
  type Object3D,
} from "three";
import { deckPoint, type FlightState, type SceneGeometry } from "../flight/flight";
import type { BoosterRig } from "../rig/booster";
import { EngineFlame } from "./flame";
import { NOISE3 } from "./glsl";
import { Particles, puffTexture, type ParticleContext } from "./particles";

const PLUME_SMOKE = new Color(0.36, 0.35, 0.34);
const STEAM = new Color(0.82, 0.82, 0.84);
const RCS_GAS = new Color(0.95, 0.97, 1.0);

/**
 * Le feu qui s'écrase sur le pont : un effet de surface, dessiné à la résolution de l'écran (pas un volume
 * échantillonné). Centre blanc-jaune là où frappe le jet, langues de feu orangées qui fusent vers l'extérieur et
 * se déchirent, bord irrégulier. Additif : il ne fait qu'ajouter de la lumière sur le pont.
 */
function deckGlow(): Mesh {
  const material = new ShaderMaterial({
    uniforms: { uIntensity: { value: 0 }, uTime: { value: 0 } },
    vertexShader: /* glsl */ `varying vec2 vUv; void main() { vUv = uv; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }`,
    fragmentShader: /* glsl */ `
      uniform float uIntensity;
      uniform float uTime;
      varying vec2 vUv;
      ${NOISE3}
      void main() {
        vec2 q = (vUv - 0.5) * 2.0;      // −1 … 1 sur le disque
        float d = length(q);
        vec2 dir = q / max(d, 1e-4);
        // langues de feu : bruit en direction (fixe autour du point d'impact) et en rayon (qui fuit vers l'extérieur)
        float tongues = noise(vec3(dir * 3.2, d * 5.0 - uTime * 7.0)) * 0.65
                      + noise(vec3(dir * 7.5, d * 11.0 - uTime * 11.0)) * 0.35;
        float reach = 0.55 + 0.45 * tongues;           // jusqu'où va chaque langue
        float sheet = 1.0 - smoothstep(reach - 0.25, reach, d);
        float hot = exp(-d * d * 14.0);                // là où le jet frappe
        vec3 orange = vec3(1.0, 0.34, 0.06);
        vec3 yellow = vec3(1.0, 0.62, 0.18);
        vec3 white = vec3(1.0, 0.88, 0.62);
        vec3 color = mix(orange, yellow, smoothstep(0.2, 0.8, sheet * (1.0 - d) + 0.3 * tongues));
        color = mix(color, white, hot);
        float light = sheet * (1.2 + 1.6 * tongues) * (1.0 - d * 0.6) + hot * 5.0;
        gl_FragColor = vec4(color * light * uIntensity, 1.0);
      }`,
    transparent: true,
    depthWrite: false,
    blending: AdditiveBlending,
    polygonOffset: true,
    polygonOffsetFactor: -4,
  });
  const mesh = new Mesh(new CircleGeometry(1, 96), material);
  mesh.renderOrder = 1;
  return mesh;
}

export class Exhaust {
  readonly flame: EngineFlame;
  private readonly smoke: Particles;
  private readonly puffs: Particles;
  private readonly glow = deckGlow();
  private readonly ctx: ParticleContext;
  private readonly exit = new Vector3();
  private readonly dir = new Vector3();
  private smokeDebt = 0;
  private readonly puffDebt: number[];
  /** Intensité de l'impact du jet sur le pont (0 à 1) : pour secouer la caméra et pour le son. */
  impingement = 0;
  /** Activité des RCS (0 à 1) : pour le son. */
  rcsActivity = 0;

  constructor(
    private readonly physics: Object3D,
    private readonly booster: BoosterRig,
    private readonly geometry: SceneGeometry,
  ) {
    this.ctx = {
      deckPoint: new Vector3(),
      deckNormal: new Vector3(),
      deckHalf: booster.rig.barge.deck_half,
      flamePoint: new Vector3(),
      flameLight: 0,
      camera: new Vector3(),
    };
    this.flame = new EngineFlame(booster.rig.engine.exit_radius);
    booster.exhaust.add(this.flame.group);
    const texture = puffTexture();
    this.smoke = new Particles({ max: 2600, texture, drag: 0.9, buoyancy: 0.6 });
    this.puffs = new Particles({ max: 600, texture, drag: 3.5, buoyancy: 0 });
    this.puffDebt = booster.rig.rcs.map(() => 0);
    physics.add(this.smoke.mesh, this.puffs.mesh, this.glow);
  }

  /**
   * dt : pas du vol (s) ; velocity : vitesse de la fusée ; camera : position de la caméra dans le repère physique.
   * `draw` faux : simulation seule (préchauffage après un saut), sans envoi des particules à la carte graphique.
   */
  update(dt: number, state: FlightState, velocity: Vector3, camera: Vector3, snap: boolean, draw = true): void {
    if (snap) {
      this.smoke.clear();
      this.puffs.clear();
    }
    const c = this.ctx;
    c.camera.copy(camera);
    c.deckNormal.set(0, 0, 1).applyQuaternion(state.bargeQuaternion);
    deckPoint(state.bargePosition, state.bargeQuaternion, this.geometry, c.deckPoint);

    // sortie de la tuyère et direction du jet, dans le repère de la physique
    const q = state.quaternion;
    this.exit.copy(this.booster.exhaust.position).applyQuaternion(q).add(state.position);
    this.dir.set(0, 0, -1).applyQuaternion(_q.copy(q).multiply(this.booster.gimbal));

    // ce que le jet rencontre : le pont s'il tombe dans son emprise, sinon la mer (z = 0)
    const onDeck = this.jetHitsDeck(state);
    const surfacePoint = onDeck ? c.deckPoint : _origin;
    const surfaceNormal = onDeck ? c.deckNormal : _up;
    const facing = -this.dir.dot(surfaceNormal);
    const height = _p.copy(this.exit).sub(surfacePoint).dot(surfaceNormal);
    const room = facing > 0.2 ? height / facing : Infinity;

    // la surface en coordonnées monde : la flamme s'y arrête
    this.physics.updateWorldMatrix(true, false);
    this.flame.setDeck(
      _p.copy(surfacePoint).applyMatrix4(this.physics.matrixWorld),
      _v.copy(surfaceNormal).transformDirection(this.physics.matrixWorld),
    );
    this.flame.update(dt, state.throttle, room, snap);
    const on = this.flame.shown;
    const reach = this.flame.reach;
    this.impingement = on > 0.05 ? Math.max(0, 1 - (room - 0.5) / (reach + 6)) : 0;

    // point d'impact (ou bout du panache) et lueur sur le pont
    c.flamePoint.copy(this.exit).addScaledVector(this.dir, Math.min(this.flame.length, room));
    c.flameLight = on;
    const hit = onDeck && room < reach + 6 && on > 0.02;
    this.glow.visible = hit;
    if (hit) {
      this.glow.position.copy(this.exit).addScaledVector(this.dir, room).addScaledVector(c.deckNormal, 0.02);
      this.glow.quaternion.copy(state.bargeQuaternion);
      this.glow.scale.setScalar(1.0 + 3.0 * this.impingement);
      const u = (this.glow.material as ShaderMaterial).uniforms;
      u.uIntensity.value = on * this.impingement;
      u.uTime.value += dt;
    }

    if (dt > 0) {
      this.emitSmoke(dt, on, room, velocity);
      this.emitPuffs(dt, state, velocity);
    }
    this.smoke.update(dt, c, draw);
    this.puffs.update(dt, c, draw);
  }

  /** Le prolongement du jet touche-t-il le pont dans son emprise (repère de la barge) ? */
  private jetHitsDeck(state: FlightState): boolean {
    const c = this.ctx;
    const facing = -this.dir.dot(c.deckNormal);
    if (facing <= 0.2) return false;
    const t = _p.copy(this.exit).sub(c.deckPoint).dot(c.deckNormal) / facing;
    const local = _p.copy(this.exit).addScaledVector(this.dir, t).sub(state.bargePosition);
    local.applyQuaternion(_q.copy(state.bargeQuaternion).invert());
    return Math.max(Math.abs(local.x), Math.abs(local.y)) <= c.deckHalf;
  }

  private emitSmoke(dt: number, on: number, room: number, velocity: Vector3): void {
    if (on < 0.05) return;
    const impinge = this.impingement;
    // traînée du panache en vol, beaucoup de vapeur quand le jet frappe le pont
    this.smokeDebt += dt * on * (35 + 420 * impinge);
    const along = Math.min(this.flame.length, room);
    while (this.smokeDebt >= 1) {
      this.smokeDebt -= 1;
      const nearDeck = impinge > 0.05 && Math.random() < 0.85;
      if (nearDeck) {
        const p = _p.copy(this.exit).addScaledVector(this.dir, room * (0.7 + 0.3 * Math.random()));
        const v = _v.copy(this.dir).multiplyScalar(18 + 20 * Math.random());
        v.x += (Math.random() - 0.5) * 8;
        v.y += (Math.random() - 0.5) * 8;
        this.smoke.emit(p, v, { size0: 0.8, size1: 5 + 4 * impinge, life: 3.2, alpha: 0.5, color: STEAM, glow: 1 });
      } else {
        const p = _p.copy(this.exit).addScaledVector(this.dir, along * (0.6 + 0.5 * Math.random()));
        const v = _v.copy(velocity).multiplyScalar(0.25).addScaledVector(this.dir, 10 + 8 * Math.random());
        this.smoke.emit(p, v, { size0: 0.7, size1: 4.2, life: 2.6, alpha: 0.32, color: PLUME_SMOKE, glow: 0.7 });
      }
    }
  }

  private emitPuffs(dt: number, state: FlightState, velocity: Vector3): void {
    const q = state.quaternion;
    const nozzles = this.booster.rig.rcs;
    let total = 0;
    for (let k = 0; k < nozzles.length; k++) {
      const nozzle = nozzles[k];
      const w = nozzle.w;
      const activation = Math.min(1, Math.max(0, w[0] * state.rcs[0] + w[1] * state.rcs[1] + w[2] * state.rcs[2]));
      total += activation;
      if (activation < 0.08) {
        this.puffDebt[k] = 0;
        continue;
      }
      this.puffDebt[k] += dt * 90 * activation;
      const dir = _d.set(nozzle.dir[0], nozzle.dir[1], nozzle.dir[2]).applyQuaternion(q);
      while (this.puffDebt[k] >= 1) {
        this.puffDebt[k] -= 1;
        const p = _p.set(nozzle.pos[0], nozzle.pos[1], nozzle.pos[2]).applyQuaternion(q).add(state.position);
        const v = _v.copy(velocity).addScaledVector(dir, 14 + 10 * Math.random());
        v.x += (Math.random() - 0.5) * 2;
        v.y += (Math.random() - 0.5) * 2;
        v.z += (Math.random() - 0.5) * 2;
        this.puffs.emit(p, v, { size0: 0.08, size1: 1.3 * activation + 0.3, life: 0.55, alpha: 0.55, color: RCS_GAS });
      }
    }
    this.rcsActivity = Math.min(1, total / 2); // en général deux tuyères travaillent ensemble
  }
}

const _q = new Quaternion();
const _p = new Vector3();
const _v = new Vector3();
const _d = new Vector3();
const _origin = new Vector3();
const _up = new Vector3(0, 0, 1);
