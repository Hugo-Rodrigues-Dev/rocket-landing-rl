/**
 * La flamme du moteur central, d'après les images d'atterrissage du Falcon 9 (kérosène, au niveau de la mer) :
 * un jet éblouissant, presque blanc au centre, jaune puis orangé sur la frange, qui part de la tuyère (on la voit
 * pleine de lumière par en dessous), s'évase doucement et s'écrase sur le pont, où le feu s'étale en galette.
 * Pas de fumée dans la flamme : la fumée et la vapeur sont des particules à part (exhaust.ts).
 *
 * Rendu : une marche de rayons (40 pas, décalés d'un motif fixe et fin d'un pixel à l'autre : ni tranches ni grain) dans un cylindre englobant, avec
 * auto-absorption : la flamme est optiquement épaisse, son éclat plafonne et reste le même de profil ou dans l'axe.
 * - Le jet est un profil gaussien autour de son axe ; un bruit lisse qui défile vers le bas le fait respirer.
 * - Au-dessus du plan de sortie, seule la tuyère centrale émet (dans son ouverture) : aucune lueur ne se superpose aux
 *   tuyères voisines, qui sont derrière.
 * - Le pont arrête le rayon (calcul exact du plan du pont) : la flamme ne le traverse jamais. Le feu qui s'y écrase
 *   est un effet de surface, net, dessiné sur le pont (exhaust.ts).
 * Mélange additif : une flamme ne fait qu'ajouter de la lumière. Le cœur dépasse le seuil du halo (bloom).
 *
 * Repère : celui du groupe posé à la sortie de la tuyère par BoosterRig, le jet vers −z, en mètres.
 */
import { NOISE3 } from "./glsl";
import {
  AdditiveBlending,
  CylinderGeometry,
  DoubleSide,
  Group,
  Matrix4,
  Mesh,
  PointLight,
  ShaderMaterial,
  Vector3,
} from "three";

/** Intensité de la lumière du jet à pleine poussée (cd) : les autres effets s'expriment en fraction de celle-ci. */
export const FLAME_LIGHT = 1600;
const THROAT = 0.26; // m au-dessus du plan de sortie : la lumière remplit la tuyère jusqu'au col
const THROAT_RADIUS = 0.045; // m
const STEPS = 40;
const SPREAD = 3.6; // rayon du jet au bout, en rayons de sortie

const VERTEX = /* glsl */ `
uniform float uRadius;   // rayon du cylindre englobant (m)
uniform float uLength;   // longueur du jet (m)
varying vec3 vPos;
void main() {
  // cylindre unitaire le long de −z (0 → −1), mis à l'échelle, du col de la tuyère jusqu'au bout du jet
  vPos = vec3(position.xy * uRadius, ${THROAT.toFixed(3)} + position.z * (uLength + ${THROAT.toFixed(3)}));
  gl_Position = projectionMatrix * modelViewMatrix * vec4(vPos, 1.0);
}
`;

const FRAGMENT = /* glsl */ `
uniform float uTime;
uniform float uRadius;
uniform float uLength;
uniform float uExit;       // rayon de sortie de la tuyère (m)
uniform float uIntensity;  // 0 éteint … 1 pleine poussée (un peu plus au flash d'allumage)
uniform vec3 uCamera;      // caméra dans le repère de la flamme (m)
uniform vec3 uDeckNormal;  // plan du pont dans le repère de la flamme : dot(p, n) = d
uniform float uDeckOffset;
varying vec3 vPos;

${NOISE3}

/** Couleur du feu selon sa chaleur 0…1 : orangé, jaune, blanc-jaune. */
vec3 fireColor(float heat) {
  vec3 c = mix(vec3(1.0, 0.3, 0.05), vec3(1.0, 0.58, 0.14), smoothstep(0.05, 0.5, heat));
  return mix(c, vec3(1.0, 0.86, 0.6), smoothstep(0.45, 0.95, heat));
}

void main() {
  vec3 ro = uCamera;
  vec3 rd = normalize(vPos - ro);
  float zTop = ${THROAT.toFixed(3)};

  // faces avant si la caméra est dehors, faces arrière si elle est dedans : un seul fragment par rayon
  bool inside = dot(ro.xy, ro.xy) < uRadius * uRadius && ro.z < zTop && ro.z > -uLength;
  if (gl_FrontFacing == inside) discard;

  // entrée et sortie du rayon dans le cylindre englobant
  float a = dot(rd.xy, rd.xy);
  float b = 2.0 * dot(ro.xy, rd.xy);
  float c = dot(ro.xy, ro.xy) - uRadius * uRadius;
  float disc = b * b - 4.0 * a * c;
  if (disc < 0.0 || a < 1e-8) discard;
  float sq = sqrt(disc);
  float tz0 = (-uLength - ro.z) / rd.z;
  float tz1 = (zTop - ro.z) / rd.z;
  float tNear = max(max((-b - sq) / (2.0 * a), min(tz0, tz1)), 0.0);
  float tFar = min((-b + sq) / (2.0 * a), max(tz0, tz1));

  // le pont arrête le rayon
  float h0 = dot(ro, uDeckNormal) - uDeckOffset;
  float dn = dot(rd, uDeckNormal);
  if (h0 >= 0.0) { if (dn < 0.0) tFar = min(tFar, -h0 / dn); }   // caméra au-dessus : le rayon s'arrête au pont
  else if (dn > 0.0) tNear = max(tNear, -h0 / dn);                 // caméra plus bas : seule la partie au-dessus
  else discard;
  if (tFar <= tNear) discard;

  float ds = (tFar - tNear) / float(${STEPS});
  // décalage des échantillons propre à chaque pixel (bruit de gradient entrelacé) : efface les tranches, sans grain
  float jitter = fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(0.06711056, 0.00583715))));
  vec3 light = vec3(0.0);
  float through = 1.0; // part de lumière qui traverse encore : la flamme est optiquement épaisse, son éclat plafonne
  #define EMIT(color, brightness, depth) { float dt_ = (depth); light += through * (1.0 - exp(-dt_)) * (color) * (brightness); through *= exp(-dt_); }
  for (int i = 0; i < ${STEPS}; i++) {
    vec3 p = ro + rd * (tNear + (float(i) + jitter) * ds);
    float r2 = dot(p.xy, p.xy);

    if (p.z > 0.0) {
      // dans la tuyère centrale seulement : sa gorge pleine de lumière, rien autour (les autres moteurs)
      float Rin = mix(uExit * 0.97, ${THROAT_RADIUS.toFixed(3)}, p.z / zTop);
      float inBell = 1.0 - smoothstep(0.8, 1.0, sqrt(r2) / Rin);
      EMIT(vec3(1.0, 0.82, 0.55), 7.0, inBell * 2.5 * ds / uExit);
      if (through < 0.02) break;
      continue;
    }

    float s = clamp(-p.z / uLength, 0.0, 1.0); // 0 à la sortie, 1 au bout
    // loin du jet (au-delà de sa lueur), rien à ajouter : on saute le bruit, le plus coûteux
    float R0 = uExit * (1.0 + ${(SPREAD - 1.0).toFixed(2)} * pow(s, 0.85)) * 1.08;
    if (r2 > 10.0 * R0 * R0) continue;
    float flow = noise(vec3(p.xy / uExit * 0.6, (p.z + uTime * 22.0) / (uExit * 3.0)));
    float R = uExit * (1.0 + ${(SPREAD - 1.0).toFixed(2)} * pow(s, 0.85)) * (0.92 + 0.16 * flow);
    float rr = r2 / (R * R);

    // jet plein aux bords nets (plateau), frange douce autour, stries fines qui défilent le long du jet
    float rho = sqrt(rr);
    float body = (1.0 - smoothstep(0.62, 1.0, rho)) * 0.85 + 0.15 * exp(-rr * 1.5);
    float core = (1.0 - smoothstep(0.15, 0.5, rho)) * (1.0 - 0.6 * s);
    float streak = noise(vec3(atan(p.y, p.x) * 4.0, rho * 3.0, (p.z + uTime * 26.0) / (uExit * 5.0)));
    body *= 0.8 + 0.4 * streak;
    // disques de Mach : des losanges dans le jet (pas des galettes), discrets au niveau de la mer
    float cell = fract(-p.z / (uExit * 2.6));
    float diamond = 1.0 - (abs(cell - 0.5) * 1.8 + rho * 1.7);
    float beads = 0.35 * smoothstep(0.0, 0.4, diamond) * (1.0 - smoothstep(0.0, 0.22, s));
    float aura = exp(-rr * 0.3) * 0.1 * smoothstep(0.0, 0.25, s);
    float tail = 1.0 - smoothstep(0.8, 1.0, s + 0.08 * (flow - 0.5));
    float glow = (body * (0.75 + 0.5 * flow) + 0.6 * beads) * tail;
    EMIT(fireColor(body * 0.6 + core + 0.5 * beads), 3.6 + 8.0 * core + 3.0 * beads, glow * 2.2 * ds / uExit);
    light += through * vec3(1.0, 0.38, 0.07) * aura * tail * ds / uExit;
    if (through < 0.02) break; // flamme opaque : ce qui est derrière ne se voit plus
  }
  gl_FragColor = vec4(light * 0.6 * uIntensity, 1.0);
}
`;

export class EngineFlame {
  readonly group = new Group();
  /** Lumière du jet, sous la fusée : domine la scène au crépuscule, éclaire le pont, les jambes et la mer, et projette
   *  les ombres des jambes sur le pont. Toujours présente (intensité nulle à l'arrêt) : pas de recompilation des
   *  shaders à chaque allumage. */
  readonly light = new PointLight(0xff9a48, 0, 120, 2);
  /** Lumière juste sous la sortie : éclaire de près les tuyères voisines et le bouclier thermique. */
  private readonly nozzleLight = new PointLight(0xffb060, 0, 2.5, 2);
  /** Poussée affichée : suit la commande avec une courte montée (allumage) et une extinction plus douce. */
  shown = 0;
  /** Longueur du jet à la poussée affichée, sans obstacle (m). */
  reach = 0;
  /** Longueur actuelle du jet, coupée au pont (m). */
  length = 0;
  private time = 0;
  private flash = 0;
  private readonly volume: Mesh;
  private readonly material: ShaderMaterial;
  /** Plan du pont, en coordonnées monde (Three.js) : fixé par Exhaust à chaque pas. */
  private readonly deckPoint = new Vector3(0, -1e6, 0);
  private readonly deckNormal = new Vector3(0, 1, 0);

  constructor(private readonly exitRadius: number) {
    this.material = new ShaderMaterial({
      uniforms: {
        uTime: { value: 0 },
        uRadius: { value: 1 },
        uLength: { value: 1 },
        uExit: { value: exitRadius },
        uIntensity: { value: 0 },
        uCamera: { value: new Vector3() },
        uDeckNormal: { value: new Vector3(0, 0, 1) },
        uDeckOffset: { value: -1e6 },
      },
      vertexShader: VERTEX,
      fragmentShader: FRAGMENT,
      transparent: true,
      depthWrite: false,
      side: DoubleSide, // le shader garde les faces avant (caméra dehors) ou arrière (caméra dedans)
      blending: AdditiveBlending,
    });
    const geometry = new CylinderGeometry(1, 1, 1, 32, 1, false).translate(0, -0.5, 0).rotateX(Math.PI / 2);
    this.volume = new Mesh(geometry, this.material);
    this.volume.frustumCulled = false;
    this.volume.renderOrder = 2;
    const inverse = new Matrix4();
    const p = new Vector3();
    this.volume.onBeforeRender = (_renderer, _scene, camera) => {
      // caméra et pont dans le repère de la flamme : la marche de rayons se fait en mètres, dans ce repère
      inverse.copy(this.volume.matrixWorld).invert();
      const u = this.material.uniforms;
      u.uCamera.value.setFromMatrixPosition(camera.matrixWorld).applyMatrix4(inverse);
      const n = u.uDeckNormal.value.copy(this.deckNormal).transformDirection(inverse);
      u.uDeckOffset.value = n.dot(p.copy(this.deckPoint).applyMatrix4(inverse));
    };
    this.light.position.set(0, 0, -1.5);
    this.light.castShadow = true;
    this.light.shadow.mapSize.set(512, 512);
    this.light.shadow.camera.near = 0.2;
    this.light.shadow.camera.far = 60;
    this.light.shadow.bias = -0.002;
    this.light.shadow.radius = 4;
    this.nozzleLight.position.set(0, 0, -0.3);
    this.group.add(this.volume, this.light, this.nozzleLight);
  }

  /** Plan du pont (coordonnées monde) : la flamme s'y arrête et s'y étale. */
  setDeck(point: Vector3, normal: Vector3): void {
    this.deckPoint.copy(point);
    this.deckNormal.copy(normal).normalize();
  }

  /**
   * dt : pas du vol (s). throttle : commande (0 éteint, 0,6 à 1). room : place libre jusqu'au pont le long du jet (m).
   * snap : vrai après un saut dans le vol (pas de transition).
   */
  update(dt: number, throttle: number, room: number, snap: boolean): void {
    if (snap) this.shown = throttle;
    else {
      // inertie d'un vrai moteur : montée en ~70 ms, extinction en ~0,3 s. Les coupures de 0,1 s de la politique
      // deviennent des baisses d'intensité du jet, pas des allumages-extinctions (le HUD montre la vraie commande).
      const rate = throttle > this.shown ? 14 : 3.5;
      this.shown += (throttle - this.shown) * (1 - Math.exp(-rate * dt));
      if (throttle > 0.3 && this.shown < 0.3) this.flash = 1;
    }
    this.time += dt;
    this.flash *= Math.exp(-dt * 9);
    const on = this.shown;
    const flicker = 0.95 + 0.05 * Math.sin(this.time * 61) * Math.sin(this.time * 23.7);
    // ~7 m à pleine poussée (un peu plus de la moitié de la fusée, comme sur les images), plus court au ralenti
    this.reach = (3.0 + 4.5 * on) * Math.min(1, on * 3);
    this.length = Math.min(this.reach, Math.max(room, 0.05));

    const u = this.material.uniforms;
    u.uTime.value = this.time;
    u.uLength.value = Math.max(this.length, 0.05);
    u.uRadius.value = this.exitRadius * SPREAD * 2.3; // englobe le jet, sa respiration et sa lueur
    u.uIntensity.value = Math.min(1, on * 4) * flicker * (1 + 0.5 * this.flash);
    this.volume.visible = on > 0.01;
    this.light.shadow.autoUpdate = on > 0.01; // moteur éteint : pas de 6 passes d'ombre pour une lumière nulle
    this.light.intensity = FLAME_LIGHT * on * flicker * (1 + this.flash);
    this.light.position.z = -Math.min(1.5, this.length * 0.5);
    this.nozzleLight.intensity = 40 * on * flicker * (1 + this.flash);
  }
}
