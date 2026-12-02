/**
 * Système de particules : quads face à la caméra, instanciés, réserve fixe (aucune allocation en vol).
 * Utilisé pour la fumée du moteur et les bouffées des RCS. Coordonnées de la physique (z vers le haut).
 *
 * Particules « douces » : chaque fragment connaît sa hauteur au-dessus de ce qu'il survole (le pont dans l'emprise
 * de la barge, la mer ailleurs) et s'estompe en s'en approchant. Un sprite qui traverse le pont n'y laisse donc pas
 * de ligne de coupe nette.
 */
import {
  AdditiveBlending,
  CanvasTexture,
  Color,
  DynamicDrawUsage,
  InstancedBufferAttribute,
  InstancedBufferGeometry,
  Mesh,
  NormalBlending,
  PlaneGeometry,
  Matrix4,
  ShaderMaterial,
  SRGBColorSpace,
  Vector3,
  type Texture,
} from "three";

export interface ParticleOptions {
  max: number;
  texture: Texture;
  /** Freinage par l'air (1/s). */
  drag: number;
  /** Poussée d'Archimède (m/s², vers le haut). */
  buoyancy: number;
  /** Vent (m/s) vers lequel les particules sont entraînées. */
  wind?: Vector3;
  /** Lumière qui s'ajoute (feu) plutôt que matière qui couvre (fumée) ; dessinées après la fumée. */
  additive?: boolean;
}

const WIND = new Vector3(2.2, 1.1, 0); // brise du soir, la même pour toute la fumée

export interface Emission {
  size0: number;
  size1: number;
  life: number;
  alpha: number;
  color: Color;
  /** Part de la lueur de la flamme reçue (0 : aucune). */
  glow?: number;
}

/** Ce qui entoure les particules à cette image : pont, mer, flamme, caméra (repère de la physique). */
export interface ParticleContext {
  deckPoint: Vector3;
  deckNormal: Vector3;
  /** Demi-côté du pont (m) : en dehors, les particules tombent jusqu'à la mer. */
  deckHalf: number;
  flamePoint: Vector3;
  flameLight: number;
  camera: Vector3;
}

const FLAME_TINT = new Color(1.0, 0.45, 0.12);

export class Particles {
  readonly mesh: Mesh;
  private readonly o: ParticleOptions;
  private count = 0;
  private readonly pos: Float32Array;
  private readonly vel: Float32Array;
  private readonly age: Float32Array;
  private readonly life: Float32Array;
  private readonly size: Float32Array;
  private readonly alpha: Float32Array;
  private readonly color: Float32Array;
  private readonly glow: Float32Array;
  private readonly rot: Float32Array;
  private readonly spin: Float32Array;
  private readonly order: Uint16Array;
  private readonly depth: Float32Array;
  private readonly attr: Record<"iPos" | "iColor" | "iSize" | "iAlpha" | "iRot", InstancedBufferAttribute>;
  private readonly attrList: InstancedBufferAttribute[];
  private readonly wind: Vector3;
  private readonly material: ShaderMaterial;

  constructor(options: ParticleOptions) {
    this.o = options;
    const n = options.max;
    this.pos = new Float32Array(n * 3);
    this.vel = new Float32Array(n * 3);
    this.age = new Float32Array(n);
    this.life = new Float32Array(n);
    this.size = new Float32Array(n * 2);
    this.alpha = new Float32Array(n);
    this.color = new Float32Array(n * 3);
    this.glow = new Float32Array(n);
    this.rot = new Float32Array(n);
    this.spin = new Float32Array(n);
    this.order = new Uint16Array(n);
    this.depth = new Float32Array(n);

    const geometry = new InstancedBufferGeometry();
    const quad = new PlaneGeometry(1, 1);
    geometry.index = quad.index;
    geometry.setAttribute("position", quad.getAttribute("position"));
    geometry.setAttribute("uv", quad.getAttribute("uv"));
    const make = (name: string, itemSize: number) => {
      const a = new InstancedBufferAttribute(new Float32Array(n * itemSize), itemSize).setUsage(DynamicDrawUsage);
      geometry.setAttribute(name, a);
      return a;
    };
    this.attr = { iPos: make("iPos", 3), iColor: make("iColor", 3), iSize: make("iSize", 1), iAlpha: make("iAlpha", 1), iRot: make("iRot", 1) };
    this.attrList = Object.values(this.attr);
    this.wind = options.wind ?? WIND;
    geometry.instanceCount = 0;

    const viewToPhysics = new Matrix4();
    const material = new ShaderMaterial({
      uniforms: {
        map: { value: options.texture },
        uViewToPhysics: { value: viewToPhysics },
        uDeckPoint: { value: new Vector3() },
        uDeckNormal: { value: new Vector3(0, 0, 1) },
        uDeckHalf: { value: 0 },
      },
      vertexShader: /* glsl */ `
        attribute vec3 iPos;
        attribute vec3 iColor;
        attribute float iSize;
        attribute float iAlpha;
        attribute float iRot;
        uniform mat4 uViewToPhysics;
        varying vec2 vUv;
        varying vec3 vColor;
        varying float vAlpha;
        varying vec3 vPhysics;
        varying float vSize;
        void main() {
          vUv = uv;
          vColor = iColor;
          vAlpha = iAlpha;
          vec4 mv = modelViewMatrix * vec4(iPos, 1.0);
          float c = cos(iRot), s = sin(iRot);
          mv.xy += vec2(c * position.x - s * position.y, s * position.x + c * position.y) * iSize;
          vPhysics = (uViewToPhysics * mv).xyz; // ce coin du sprite, dans le repère de la physique
          vSize = iSize;
          gl_Position = projectionMatrix * mv;
        }`,
      fragmentShader: /* glsl */ `
        uniform sampler2D map;
        uniform vec3 uDeckPoint;
        uniform vec3 uDeckNormal;
        uniform float uDeckHalf;
        varying vec2 vUv;
        varying vec3 vColor;
        varying float vAlpha;
        varying vec3 vPhysics;
        varying float vSize;
        void main() {
          vec4 t = texture2D(map, vUv);
          // hauteur au-dessus de la surface survolée : le pont dans l'emprise de la barge, la mer (z = 0) ailleurs
          vec3 r = vPhysics - uDeckPoint;
          bool overDeck = max(abs(r.x), abs(r.y)) < uDeckHalf + 0.15;
          float height = overDeck ? dot(r, uDeckNormal) : vPhysics.z;
          float soft = smoothstep(0.0, clamp(0.15 * vSize, 0.25, 0.8), height); // juste assez pour effacer la coupe
          float a = t.a * vAlpha * soft;
          if (a < 0.002) discard;
          gl_FragColor = vec4(vColor * t.rgb, a);
        }`,
      transparent: true,
      depthWrite: false,
      blending: options.additive ? AdditiveBlending : NormalBlending,
    });
    this.material = material;
    this.mesh = new Mesh(geometry, material);
    this.mesh.frustumCulled = false;
    this.mesh.renderOrder = options.additive ? 2 : 1; // après les objets opaques ; le feu après la fumée
    this.mesh.visible = false;
    this.mesh.onBeforeRender = (_renderer, _scene, camera) => {
      // vue → physique : inverse de (vue × modèle), pour situer chaque fragment par rapport au pont
      viewToPhysics.copy(this.mesh.matrixWorld).invert().multiply(camera.matrixWorld);
    };
  }

  emit(p: Vector3, v: Vector3, e: Emission): void {
    if (this.count >= this.o.max) return;
    const i = this.count++;
    const k = i * 3;
    this.pos[k] = p.x;
    this.pos[k + 1] = p.y;
    this.pos[k + 2] = p.z;
    this.vel[k] = v.x;
    this.vel[k + 1] = v.y;
    this.vel[k + 2] = v.z;
    this.age[i] = 0;
    this.life[i] = e.life * (0.8 + 0.4 * Math.random());
    this.size[i * 2] = e.size0;
    this.size[i * 2 + 1] = e.size1 * (0.8 + 0.4 * Math.random());
    this.alpha[i] = e.alpha;
    this.color[k] = e.color.r;
    this.color[k + 1] = e.color.g;
    this.color[k + 2] = e.color.b;
    this.glow[i] = e.glow ?? 0;
    this.rot[i] = Math.random() * Math.PI * 2;
    this.spin[i] = (Math.random() - 0.5) * 0.8;
  }

  clear(): void {
    this.count = 0;
    (this.mesh.geometry as InstancedBufferGeometry).instanceCount = 0;
    this.mesh.visible = false;
  }

  /** `draw` faux : simulation seule, sans tri ni envoi à la carte graphique (préchauffage après un saut). */
  update(dt: number, ctx: ParticleContext, draw = true): void {
    const u = this.material.uniforms;
    u.uDeckPoint.value.copy(ctx.deckPoint);
    u.uDeckNormal.value.copy(ctx.deckNormal);
    u.uDeckHalf.value = ctx.deckHalf;
    if (dt > 0) this.simulate(dt, ctx);
    if (draw) this.upload(ctx);
  }

  private simulate(dt: number, ctx: ParticleContext): void {
    const { pos, vel } = this;
    const drag = Math.exp(-this.o.drag * dt);
    const w = this.wind;
    const n = ctx.deckNormal;
    let i = 0;
    while (i < this.count) {
      this.age[i] += dt;
      if (this.age[i] >= this.life[i]) {
        this.kill(i);
        continue;
      }
      const k = i * 3;
      // entraînement par le vent et freinage : la vitesse tend vers celle du vent
      vel[k] = w.x + (vel[k] - w.x) * drag;
      vel[k + 1] = w.y + (vel[k + 1] - w.y) * drag;
      vel[k + 2] = w.z + (vel[k + 2] - w.z) * drag + this.o.buoyancy * dt;
      pos[k] += vel[k] * dt;
      pos[k + 1] += vel[k + 1] * dt;
      pos[k + 2] += vel[k + 2] * dt;
      this.rot[i] += this.spin[i] * dt;

      // Sol : le pont (s'il est sous la particule) ou la mer. Le gaz qui frappe s'étale à plat.
      _p.set(pos[k], pos[k + 1], pos[k + 2]);
      _r.copy(_p).sub(ctx.deckPoint);
      const height = _r.dot(n);
      const onDeck = Math.abs(_r.x) < ctx.deckHalf && Math.abs(_r.y) < ctx.deckHalf && height > -1.5;
      const floor = onDeck ? height : pos[k + 2];
      const floorNormal = onDeck ? n : _up;
      const radius = this.size[i * 2] * 0.25;
      if (floor < radius) {
        _v.set(vel[k], vel[k + 1], vel[k + 2]);
        const vn = _v.dot(floorNormal);
        if (vn < 0) {
          // la vitesse normale se change en étalement radial, depuis le point d'impact de la flamme
          _r.copy(_p).sub(ctx.flamePoint).addScaledVector(floorNormal, -_r.dot(floorNormal));
          if (_r.lengthSq() < 1e-4) _r.set(Math.random() - 0.5, Math.random() - 0.5, 0);
          _r.normalize();
          _v.addScaledVector(floorNormal, -vn * 1.04).addScaledVector(_r, -vn * 0.75);
          vel[k] = _v.x;
          vel[k + 1] = _v.y;
          vel[k + 2] = _v.z;
        }
        _p.addScaledVector(floorNormal, radius - floor);
        pos[k] = _p.x;
        pos[k + 1] = _p.y;
        pos[k + 2] = _p.z;
      }
      i++;
    }
  }

  private kill(i: number): void {
    const last = --this.count;
    if (i === last) return;
    this.pos.copyWithin(i * 3, last * 3, last * 3 + 3);
    this.vel.copyWithin(i * 3, last * 3, last * 3 + 3);
    this.color.copyWithin(i * 3, last * 3, last * 3 + 3);
    this.size.copyWithin(i * 2, last * 2, last * 2 + 2);
    this.age[i] = this.age[last];
    this.life[i] = this.life[last];
    this.alpha[i] = this.alpha[last];
    this.glow[i] = this.glow[last];
    this.rot[i] = this.rot[last];
    this.spin[i] = this.spin[last];
  }

  /** Trie de la plus lointaine à la plus proche (transparence) et envoie les attributs. */
  private upload(ctx: ParticleContext): void {
    const n = this.count;
    this.mesh.visible = n > 0;
    if (n === 0) return;
    for (let i = 0; i < n; i++) {
      const k = i * 3;
      const dx = this.pos[k] - ctx.camera.x;
      const dy = this.pos[k + 1] - ctx.camera.y;
      const dz = this.pos[k + 2] - ctx.camera.z;
      this.depth[i] = dx * dx + dy * dy + dz * dz;
      this.order[i] = i;
    }
    const order = this.order.subarray(0, n).sort((a, b) => this.depth[b] - this.depth[a]);
    const a = this.attr;
    const P = a.iPos.array as Float32Array;
    const C = a.iColor.array as Float32Array;
    const S = a.iSize.array as Float32Array;
    const A = a.iAlpha.array as Float32Array;
    const R = a.iRot.array as Float32Array;
    for (let j = 0; j < n; j++) {
      const i = order[j];
      const k = i * 3;
      const t = this.age[i] / this.life[i];
      const grow = 1 - (1 - t) * (1 - t); // croissance rapide puis lente
      S[j] = this.size[i * 2] + (this.size[i * 2 + 1] - this.size[i * 2]) * grow;
      A[j] = this.alpha[i] * Math.min(1, t * 12) * (1 - t) * (1 - t);
      R[j] = this.rot[i];
      P[j * 3] = this.pos[k];
      P[j * 3 + 1] = this.pos[k + 1];
      P[j * 3 + 2] = this.pos[k + 2];
      // lueur de la flamme sur la fumée proche
      const d2 =
        (this.pos[k] - ctx.flamePoint.x) ** 2 + (this.pos[k + 1] - ctx.flamePoint.y) ** 2 + (this.pos[k + 2] - ctx.flamePoint.z) ** 2;
      const lit = this.glow[i] * ctx.flameLight * Math.exp(-d2 / 30);
      C[j * 3] = this.color[k] + FLAME_TINT.r * lit;
      C[j * 3 + 1] = this.color[k + 1] + FLAME_TINT.g * lit;
      C[j * 3 + 2] = this.color[k + 2] + FLAME_TINT.b * lit;
    }
    for (const attribute of this.attrList) {
      // seulement la partie occupée des tampons (jusqu'à 2 600 particules réservées)
      attribute.clearUpdateRanges();
      attribute.addUpdateRange(0, n * attribute.itemSize);
      attribute.needsUpdate = true;
    }
    (this.mesh.geometry as InstancedBufferGeometry).instanceCount = n;
  }
}

const _p = new Vector3();
const _r = new Vector3();
const _v = new Vector3();
const _up = new Vector3(0, 0, 1);

/** Texture de bouffée : un nuage doux (gaussienne modulée par un bruit), dessiné une fois. */
export function puffTexture(size = 128): CanvasTexture {
  const canvas = document.createElement("canvas");
  canvas.width = canvas.height = size;
  const g = canvas.getContext("2d")!;
  const image = g.createImageData(size, size);
  // bruit de valeur pavé sur une grille 8 × 8, deux octaves
  let seed = 11;
  const random = () => ((seed = (seed * 16807) % 2147483647) - 1) / 2147483646;
  const grid = Array.from({ length: 64 }, random);
  const lattice = (x: number, y: number, n: number) => grid[((y % n) * 8 + (x % n)) % 64];
  const noise = (u: number, v: number, n: number) => {
    const x = u * n, y = v * n;
    const xi = Math.floor(x), yi = Math.floor(y);
    const fx = x - xi, fy = y - yi;
    const sx = fx * fx * (3 - 2 * fx), sy = fy * fy * (3 - 2 * fy);
    const a = lattice(xi, yi, n), b = lattice(xi + 1, yi, n), c = lattice(xi, yi + 1, n), d = lattice(xi + 1, yi + 1, n);
    return a + (b - a) * sx + (c - a) * sy + (a - b - c + d) * sx * sy;
  };
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const u = x / size, v = y / size;
      const r = Math.hypot(u - 0.5, v - 0.5) * 2;
      const n = 0.6 * noise(u, v, 4) + 0.4 * noise(u, v, 8);
      const alpha = Math.exp(-r * r * 3.2) * (1 - Math.min(1, r) ** 4) * (0.45 + 0.75 * n);
      const shade = 215 + 40 * n;
      const i = (y * size + x) * 4;
      image.data[i] = image.data[i + 1] = image.data[i + 2] = shade;
      image.data[i + 3] = Math.round(Math.min(1, alpha) * 255);
    }
  }
  g.putImageData(image, 0, 0);
  const texture = new CanvasTexture(canvas);
  texture.colorSpace = SRGBColorSpace;
  return texture;
}
