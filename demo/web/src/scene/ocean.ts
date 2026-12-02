/**
 * La mer : une houle de Gerstner calculée dans le vertex shader, sur une grille radiale qui suit la caméra, et un
 * shader de surface dédié, léger (un seul passage, ~38 000 sommets, pas de miroir plan ni de rendu supplémentaire).
 *
 * Ce qui fait l'aspect, dans l'ordre où l'œil le lit :
 * - Fresnel : vue de haut, l'eau est sombre et profonde ; en rasant, elle devient un miroir du ciel. Le reflet vient
 *   d'un dégradé mesuré dans le ciel lui-même (horizon, 10°, 32°, zénith ; environment.ts), plus le halo du soleil ;
 * - le soleil : un reflet net (scintillement sur les facettes) et un reflet large (le chemin de lumière vers le
 *   soleil), dont la rugosité augmente au loin, là où les petites vagues ne se résolvent plus ;
 * - l'eau elle-même : bleu profond, avec une lumière turquoise qui traverse les crêtes, surtout à contre-jour ;
 * - les petites vagues : trois couches tournées, modulées lentement, estompées au loin (ni stries ni répétition) ;
 * - l'écume autour de la coque, la lueur de la flamme qui se reflète, et la brume d'horizon commune au ciel.
 *
 * Coordonnées de Three.js (y vers le haut) ; la mer est au niveau y = 0 (z = 0 de la physique). Les vagues restent
 * petites (±0,35 m au plus) : la barge, qui suit sa propre houle physique, ne doit pas s'y noyer.
 */
import { FLAME_LIGHT } from "../effects/flame";
import {
  BufferAttribute,
  BufferGeometry,
  Color,
  DataTexture,
  LinearFilter,
  LinearMipmapLinearFilter,
  Matrix4,
  Mesh,
  RepeatWrapping,
  RGBAFormat,
  ShaderMaterial,
  Vector3,
  type Object3D,
  type PointLight,
} from "three";

/** Couleurs du ciel (linéaires) à quelques hauteurs, moyennées autour de l'horizon. */
export interface SkyGradient {
  horizon: Color;
  low: Color;
  mid: Color;
  zenith: Color;
}

export interface OceanOptions {
  sunDirection: Vector3;
  /** couleur × intensité de la lumière du soleil */
  sunRadiance: Color;
  sky: SkyGradient;
  /** couleur de la brume d'horizon (celle du bas du ciel) */
  haze: Color;
  /** densité du brouillard exponentiel², la même que celle de la scène */
  fogDensity: number;
}

interface Wave {
  /** direction de propagation (degrés, dans le plan horizontal de Three.js : x, z) */
  heading: number;
  /** longueur d'onde (m) */
  length: number;
  /** amplitude (m) */
  amplitude: number;
  /** raideur de Gerstner (0 : sinusoïde, 1 : crêtes pointues) */
  steepness: number;
}

/** Une houle dominante et ses harmoniques, autour d'une direction principale. */
const WAVES: Wave[] = [
  { heading: 20, length: 70, amplitude: 0.2, steepness: 0.35 },
  { heading: 48, length: 41, amplitude: 0.13, steepness: 0.4 },
  { heading: -8, length: 27, amplitude: 0.08, steepness: 0.45 },
  { heading: 70, length: 17, amplitude: 0.05, steepness: 0.5 },
  { heading: 5, length: 11, amplitude: 0.03, steepness: 0.5 },
  { heading: 110, length: 8, amplitude: 0.018, steepness: 0.5 },
];

const SEGMENTS = 192; // autour de la caméra
const RINGS = 200; // du pied de la caméra jusqu'à l'horizon
const INNER_RADIUS = 0.6; // m
const OUTER_RADIUS = 24000; // m

/** Teintes de l'eau (linéaires) : le fond vu de haut, et la lumière qui traverse les crêtes. */
const DEEP = new Color(0x022238);
const SCATTER = new Color(0x1d8c86);

export class Ocean {
  readonly mesh: Mesh;
  private readonly material: ShaderMaterial;
  private readonly bargeInverse = new Matrix4();

  constructor(options: OceanOptions) {
    const { sky } = options;
    this.material = new ShaderMaterial({
      uniforms: {
        uTime: { value: 0 },
        uDetail: { value: detailNormals(512) },
        uWaveDir: { value: WAVES.map((w) => new Vector3(Math.cos(rad(w.heading)), 0, Math.sin(rad(w.heading)))) },
        uWaveParams: { value: WAVES.map((w) => new Vector3(w.length, w.amplitude, w.steepness)) },
        uSunDir: { value: options.sunDirection.clone().normalize() },
        uSunRadiance: { value: options.sunRadiance.clone() },
        uSky: { value: [sky.horizon, sky.low, sky.mid, sky.zenith].map((c) => c.clone()) },
        uHaze: { value: options.haze.clone() },
        uFogDensity: { value: options.fogDensity },
        uDeep: { value: DEEP.clone() },
        uScatter: { value: SCATTER.clone() },
        uBargeInverse: { value: this.bargeInverse },
        uFlamePosition: { value: new Vector3() },
        uFlameRadiance: { value: new Color(0, 0, 0) },
        uHullHalf: { value: 0 },
      },
      vertexShader: VERTEX,
      fragmentShader: FRAGMENT,
    });
    this.mesh = new Mesh(radialGrid(), this.material);
    this.mesh.frustumCulled = false; // la grille suit la caméra et se déforme dans le shader
    // dessinée après la barge et la fusée : le test de profondeur écarte les pixels qu'elles cachent
    this.mesh.renderOrder = 1;
  }

  /** Demi-côté de la coque de la barge (rig.json) : l'écume borde la coque. */
  setHullHalf(half: number): void {
    this.material.uniforms.uHullHalf.value = half;
  }

  /** Fait avancer la houle, recentre la grille sous la caméra, suit la barge (écume) et la flamme (reflet). */
  update(dt: number, camera: Vector3, barge: Object3D, flame: PointLight): void {
    const u = this.material.uniforms;
    u.uTime.value += dt;
    this.mesh.position.set(camera.x, 0, camera.z);
    barge.updateWorldMatrix(true, false);
    this.bargeInverse.copy(barge.matrixWorld).invert();
    flame.getWorldPosition(u.uFlamePosition.value);
    // puissance relative du moteur (0 … 1, un peu plus au flash d'allumage) : le reflet ne dépend pas du réglage de la lumière
    u.uFlameRadiance.value.copy(flame.color).multiplyScalar(flame.visible ? flame.intensity / FLAME_LIGHT : 0);
  }
}

const rad = (deg: number) => (deg * Math.PI) / 180;

/** Anneaux à espacement géométrique : serrés près de la caméra, lâches à l'horizon. */
function radialGrid(): BufferGeometry {
  const positions = new Float32Array((SEGMENTS * RINGS + 1) * 3);
  const growth = Math.pow(OUTER_RADIUS / INNER_RADIUS, 1 / (RINGS - 1));
  let i = 3; // sommet 0 : le centre
  for (let r = 0; r < RINGS; r++) {
    const radius = INNER_RADIUS * Math.pow(growth, r);
    for (let s = 0; s < SEGMENTS; s++) {
      const a = (s / SEGMENTS) * Math.PI * 2;
      positions[i++] = radius * Math.cos(a);
      positions[i++] = 0;
      positions[i++] = radius * Math.sin(a);
    }
  }
  const index: number[] = [];
  const at = (r: number, s: number) => 1 + r * SEGMENTS + (s % SEGMENTS);
  for (let s = 0; s < SEGMENTS; s++) index.push(0, at(0, s + 1), at(0, s));
  for (let r = 0; r < RINGS - 1; r++) {
    for (let s = 0; s < SEGMENTS; s++) {
      index.push(at(r, s), at(r, s + 1), at(r + 1, s));
      index.push(at(r, s + 1), at(r + 1, s + 1), at(r + 1, s));
    }
  }
  const geometry = new BufferGeometry();
  geometry.setAttribute("position", new BufferAttribute(positions, 3));
  geometry.setIndex(index);
  return geometry;
}

// ------------------------------------------------------------------------------------------------ shaders

/** Houle de Gerstner en coordonnées monde ; chaque vague s'estompe là où la grille ne peut plus la porter. */
const VERTEX = /* glsl */ `
uniform float uTime;
uniform vec3 uWaveDir[${WAVES.length}];
uniform vec3 uWaveParams[${WAVES.length}]; // longueur d'onde, amplitude, raideur
varying vec3 vWorld;
varying vec3 vWaveNormal;
varying float vWaveHeight;

void main() {
  vec3 world = (modelMatrix * vec4(position, 1.0)).xyz;
  float spacing = max(length(world.xz - cameraPosition.xz), ${INNER_RADIUS.toFixed(2)}) * ${((2 * Math.PI) / SEGMENTS).toFixed(5)};
  vec3 offset = vec3(0.0);
  vec3 n = vec3(0.0, 1.0, 0.0);
  for (int i = 0; i < ${WAVES.length}; i++) {
    float L = uWaveParams[i].x;
    float A = uWaveParams[i].y * (1.0 - smoothstep(L / 8.0, L / 4.0, spacing));
    float Q = uWaveParams[i].z;
    vec2 D = uWaveDir[i].xz;
    float k = 6.2831853 / L;
    float f = k * (dot(D, world.xz) - sqrt(9.81 / k) * uTime);
    float cf = cos(f);
    float sf = sin(f);
    offset += vec3(Q * A * D.x * cf, A * sf, Q * A * D.y * cf);
    n -= vec3(D.x * k * A * cf, Q * k * A * sf, D.y * k * A * cf);
  }
  vWorld = world + offset;
  vWaveNormal = normalize(n);
  vWaveHeight = offset.y;
  gl_Position = projectionMatrix * viewMatrix * vec4(vWorld, 1.0);
}
`;

const FRAGMENT = /* glsl */ `
uniform float uTime;
uniform sampler2D uDetail;
uniform vec3 uSunDir;
uniform vec3 uSunRadiance;
uniform vec3 uSky[4]; // horizon, 10°, 32°, zénith
uniform vec3 uHaze;
uniform float uFogDensity;
uniform vec3 uDeep;
uniform vec3 uScatter;
uniform mat4 uBargeInverse;
uniform vec3 uFlamePosition;
uniform vec3 uFlameRadiance;
uniform float uHullHalf; // demi-côté de la coque (rig.json)
varying vec3 vWorld;
varying vec3 vWaveNormal;
varying float vWaveHeight;

/** Le ciel dans la direction d (y vers le haut) : dégradé mesuré et halo du soleil. */
vec3 skyColor(vec3 d) {
  float e = clamp(d.y, 0.0, 1.0);
  vec3 c = mix(uSky[0], uSky[1], smoothstep(0.0, 0.17, e));
  c = mix(c, uSky[2], smoothstep(0.17, 0.53, e));
  c = mix(c, uSky[3], smoothstep(0.53, 0.97, e));
  float s = max(dot(d, uSunDir), 0.0);
  return c + uSunRadiance * (0.02 * pow(s, 6.0) + 0.06 * pow(s, 48.0));
}

/**
 * Pente des petites vagues : trois couches tournées, de tailles et de vitesses différentes, et une modulation lente
 * de leur intensité (des zones plus calmes, d'autres plus ridées) qui efface la répétition de la texture.
 */
vec2 detailSlope(vec2 p) {
  const mat2 turn = mat2(0.799, 0.602, -0.602, 0.799); // 37°
  const mat2 turn2 = mat2(0.276, -0.961, 0.961, 0.276); // −74°
  vec2 a = texture2D(uDetail, p / 6.3 + uTime * vec2(0.019, 0.012)).xy * 2.0 - 1.0;
  vec2 b = texture2D(uDetail, turn * p / 17.0 + uTime * vec2(-0.008, 0.013)).xy * 2.0 - 1.0;
  vec2 c = texture2D(uDetail, turn2 * p / 47.0 + uTime * vec2(0.004, -0.006)).xy * 2.0 - 1.0;
  float calm = texture2D(uDetail, turn2 * p / 233.0 + uTime * 0.002).z;
  return (a * 0.5 + turn * b * 0.6 + turn2 * c * 0.45) * mix(0.45, 1.25, calm);
}

/** Distance (m) au bord de la coque, dans le plan de la barge ; négative dessous. */
float bargeDistance() {
  vec3 local = (uBargeInverse * vec4(vWorld, 1.0)).xyz; // repère de la barge (MuJoCo : z vers le haut)
  vec2 d = abs(local.xy) - vec2(uHullHalf);
  return length(max(d, 0.0)) + min(max(d.x, d.y), 0.0);
}

/** Distribution GGX des facettes (reflet du soleil). */
float ggx(float NdH, float roughness) {
  float a2 = pow(roughness, 4.0);
  float d = NdH * NdH * (a2 - 1.0) + 1.0;
  return a2 / (3.14159265 * d * d);
}

void main() {
  vec3 toEye = cameraPosition - vWorld;
  float dist = length(toEye);
  vec3 V = toEye / dist;
  float far = smoothstep(40.0, 2500.0, dist); // 0 de près, 1 vers l'horizon

  // normale : houle + petites vagues estompées au loin
  // petites vagues : seulement là où elles se voient (4 lectures de texture épargnées sur l'horizon)
  vec2 slope = dist < 220.0 ? detailSlope(vWorld.xz) * 0.11 * (1.0 - smoothstep(15.0, 220.0, dist)) : vec2(0.0);
  vec3 N = normalize(vWaveNormal + vec3(-slope.x, 0.0, -slope.y));
  float NdV = max(dot(N, V), 0.02);

  // l'eau : bleu profond éclairé par le ciel et le soleil, lumière turquoise à travers les crêtes
  float NdL = max(dot(N, uSunDir), 0.0);
  vec3 body = uDeep * (uSky[2] * 0.8 + uSunRadiance * NdL * 0.12);
  float backlit = pow(clamp(dot(V, -uSunDir) * 0.5 + 0.5, 0.0, 1.0), 3.0);
  float crest = clamp(vWaveHeight * 2.2 + 0.4, 0.0, 1.0);
  body += uScatter * uSunRadiance * 0.012 * crest * (0.3 + 1.6 * backlit) * (1.0 - far);

  // reflet du ciel (Fresnel de Schlick, eau : F0 = 0,02). Un reflet qui part vers le bas (revers des vagues, vue
  // rasante) rencontre la vague voisine : il prend la teinte de l'eau, pas celle de l'horizon, la plus claire.
  vec3 R = reflect(-V, N);
  float fresnel = 0.02 + 0.98 * pow(1.0 - NdV, 5.0);
  vec3 reflection = mix(skyColor(vec3(R.x, max(R.y, 0.0), R.z)), body * 2.0 + uDeep * uSky[0] * 0.5,
                        smoothstep(0.0, -0.12, R.y));

  vec3 color = mix(body, reflection * 0.82, fresnel); // reflet un peu retenu : une mer bleue plutôt qu'argentée

  // soleil : scintillement net de près, chemin de lumière plus large au loin
  vec3 H = normalize(V + uSunDir);
  float NdH = max(dot(N, H), 0.0);
  float sunFresnel = 0.02 + 0.98 * pow(1.0 - max(dot(V, H), 0.0), 5.0);
  float glint = ggx(NdH, mix(0.06, 0.16, far)) * sunFresnel * NdL / (4.0 * NdV + 0.2);
  color += uSunRadiance * min(glint, 60.0);

  // lueur de la flamme : reflet de la source sur l'eau, qui décroît avec la distance
  vec3 toFlame = uFlamePosition - vWorld;
  float flameDist = length(toFlame);
  vec3 Hf = normalize(V + toFlame / flameDist);
  float flameSpec = ggx(max(dot(N, Hf), 0.0), 0.25) * 0.13 + 0.24; // reflet orangé, pas une tache
  color += uFlameRadiance * flameSpec / (1.0 + 0.05 * flameDist * flameDist);

  // écume : une bande autour de la coque, déchirée par le bruit
  float edge = bargeDistance();
  if (edge > -0.05 && edge < 1.8) { // seulement le long de la coque
    float noise = texture2D(uDetail, vWorld.xz / 3.1 + uTime * 0.03).z;
    float foam = (1.0 - smoothstep(0.0, 1.8, edge)) * smoothstep(0.62, 0.95, noise + 0.35 * (1.0 - smoothstep(0.0, 0.6, edge)));
    vec3 foamColor = vec3(0.8, 0.84, 0.86) * (uSky[2] * 0.9 + uSunRadiance * NdL * 0.25);
    color = mix(color, foamColor, foam);
  }

  // brume d'horizon : la même que celle du ciel et des objets (FogExp2)
  float fog = 1.0 - exp(-pow(uFogDensity * dist, 2.0));
  color = mix(color, uHaze, fog);

  gl_FragColor = vec4(color, 1.0);
  #include <tonemapping_fragment>
  #include <colorspace_fragment>
}
`;

// ------------------------------------------------------------------------------------------------ texture

/**
 * Petites vagues, pavables : somme de vagues aux nombres d'onde entiers (donc périodiques) dans toutes les
 * directions, d'amplitude décroissante. RG = pente (encodée 0…1), B = bruit pour l'écume.
 */
function detailNormals(size: number): DataTexture {
  const waves: { kx: number; ky: number; amp: number; phase: number }[] = [];
  let seed = 11;
  const random = () => ((seed = (seed * 16807) % 2147483647) - 1) / 2147483646;
  for (let i = 0; i < 160; i++) {
    const k = 1 + random() * 26;
    const angle = random() * Math.PI * 2;
    const kx = Math.round(k * Math.cos(angle));
    const ky = Math.round(k * Math.sin(angle));
    if (kx === 0 && ky === 0) continue;
    waves.push({ kx, ky, amp: Math.pow(Math.hypot(kx, ky), -1.75), phase: random() * Math.PI * 2 });
  }
  const sx = new Float32Array(size * size);
  const sy = new Float32Array(size * size);
  const h = new Float32Array(size * size);
  const tau = (2 * Math.PI) / size;
  let maxSlope = 0;
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      let dx = 0;
      let dy = 0;
      let height = 0;
      for (const w of waves) {
        const p = tau * (w.kx * x + w.ky * y) + w.phase;
        const c = Math.cos(p) * w.amp;
        dx += c * w.kx;
        dy += c * w.ky;
        height += Math.sin(p) * w.amp;
      }
      const j = y * size + x;
      sx[j] = dx;
      sy[j] = dy;
      h[j] = height;
      maxSlope = Math.max(maxSlope, Math.abs(dx), Math.abs(dy));
    }
  }
  let hMin = Infinity;
  let hMax = -Infinity;
  for (const v of h) {
    hMin = Math.min(hMin, v);
    hMax = Math.max(hMax, v);
  }
  const data = new Uint8Array(size * size * 4);
  for (let j = 0; j < size * size; j++) {
    data[4 * j] = Math.round((sx[j] / maxSlope) * 127.5 + 127.5);
    data[4 * j + 1] = Math.round((sy[j] / maxSlope) * 127.5 + 127.5);
    data[4 * j + 2] = Math.round(((h[j] - hMin) / (hMax - hMin)) * 255);
    data[4 * j + 3] = 255;
  }
  const texture = new DataTexture(data, size, size, RGBAFormat);
  texture.wrapS = texture.wrapT = RepeatWrapping;
  texture.generateMipmaps = true;
  texture.minFilter = LinearMipmapLinearFilter;
  texture.magFilter = LinearFilter;
  texture.anisotropy = 8;
  texture.needsUpdate = true;
  return texture;
}
