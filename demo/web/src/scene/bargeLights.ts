/**
 * Les quatre projecteurs de la barge, en haut des mâts d'angle, tournés vers le centre du pont : de vraies lumières
 * (projecteurs avec ombres : les jambes et la fusée se dessinent sur le pont), un faisceau visible dans l'air du soir
 * et une lentille qui brille (au-dessus du seuil du halo).
 *
 * Repère : celui de la barge (MuJoCo, z vers le haut). Position et cible de chaque projecteur : rig.json (écrit par
 * demo/blender/barge.py, devant chaque lentille).
 *
 * Les ombres des projecteurs ne bougent que si la fusée passe dans leur champ : elles ne sont recalculées que
 * lorsqu'elle est à moins de SHADOW_RANGE du pont (et une fois au chargement).
 */
import {
  AdditiveBlending,
  Color,
  ConeGeometry,
  Mesh,
  MeshStandardMaterial,
  Object3D,
  ShaderMaterial,
  SpotLight,
  Vector3,
} from "three";
import type { RigLamp } from "../rig/rig";
import { forEachMaterial } from "./models";

const SHADOW_RANGE = 30; // m au-dessus du pont : au-delà, la fusée ne projette rien dans le champ des projecteurs
const COLOR = new Color(0xfff1dc); // projecteurs à LED, blanc légèrement chaud
const INTENSITY = 420; // cd : à ~11 m du centre, l'éclairement est du même ordre que le soleil couchant
const LENS_GLOW = 40; // intensité d'émission de la lentille (bien au-dessus du seuil du halo)

/** Faisceau : cône ouvert, additif, qui s'estompe vers le bas et sur ses bords (pas de « tube » solide). */
function beam(length: number, radius: number): Mesh {
  const geometry = new ConeGeometry(radius, length, 40, 1, true).translate(0, -length / 2, 0).rotateX(Math.PI / 2); // sommet en 0, base en −z
  const material = new ShaderMaterial({
    uniforms: { uColor: { value: COLOR.clone() }, uStrength: { value: 0.05 } },
    vertexShader: /* glsl */ `
      varying float vAlong;
      varying vec3 vNormalView;
      varying vec3 vViewDir;
      void main() {
        vAlong = clamp(position.z / ${(-length).toFixed(2)}, 0.0, 1.0);   // 0 à la lampe, 1 au pont
        vec4 mv = modelViewMatrix * vec4(position, 1.0);
        vNormalView = normalize(normalMatrix * normal);
        vViewDir = normalize(-mv.xyz);
        gl_Position = projectionMatrix * mv;
      }`,
    fragmentShader: /* glsl */ `
      uniform vec3 uColor;
      uniform float uStrength;
      varying float vAlong;
      varying vec3 vNormalView;
      varying vec3 vViewDir;
      void main() {
        float edge = pow(abs(dot(normalize(vNormalView), normalize(vViewDir))), 1.5); // plus dense au milieu
        float fade = (1.0 - vAlong) * (1.0 - vAlong) * smoothstep(0.0, 0.04, vAlong);
        gl_FragColor = vec4(uColor * uStrength * edge * fade, 1.0);
      }`,
    transparent: true,
    depthWrite: false,
    blending: AdditiveBlending,
  });
  const mesh = new Mesh(geometry, material);
  mesh.renderOrder = 1;
  return mesh;
}

export class BargeLights {
  private readonly lights: SpotLight[] = [];
  /** Vrai : les cartes d'ombre doivent être recalculées à la prochaine image (chargement, saut, changement de vol). */
  private stale = true;
  private wasNear = false;

  constructor(barge: Object3D, lamps: RigLamp[]) {
    for (const lamp of lamps) {
      const head = new Vector3(...lamp.position);
      const aim = new Vector3(...lamp.target);
      const light = new SpotLight(COLOR, INTENSITY, 45, Math.PI / 4.2, 0.55, 2);
      light.position.copy(head);
      light.target = new Object3D();
      light.target.position.copy(aim);
      light.castShadow = true;
      light.shadow.autoUpdate = false;
      light.shadow.mapSize.set(1024, 1024);
      light.shadow.camera.near = 0.5;
      light.shadow.camera.far = 30;
      light.shadow.bias = -0.0004;
      light.shadow.normalBias = 0.03;
      light.shadow.radius = 3;
      barge.add(light, light.target);
      this.lights.push(light);

      // faisceau dans l'air : de la lentille vers le pont
      const toDeck = aim.clone().sub(head);
      const length = toDeck.length() * 1.05;
      const cone = beam(length, length * Math.tan(Math.PI / 4.2) * 0.75);
      cone.position.copy(head);
      cone.quaternion.setFromUnitVectors(new Vector3(0, 0, -1), toDeck.normalize());
      barge.add(cone);
    }

    // lentilles : le matériau « lamp » du modèle, poussé au-dessus du seuil du halo
    forEachMaterial(barge, (material) => {
      if (material instanceof MeshStandardMaterial && material.name === "lamp") {
        material.emissive.copy(COLOR);
        material.emissiveIntensity = LENS_GLOW;
      }
    });
  }

  /** À appeler après un saut dans le vol ou un changement de vol : la fusée a pu disparaître du champ. */
  invalidate(): void {
    this.stale = true;
  }

  /** `rocketAltitude` : hauteur du bas des pieds au-dessus du pont (m). */
  update(rocketAltitude: number): void {
    const near = rocketAltitude < SHADOW_RANGE;
    // une dernière fois en sortant du champ : l'ombre de la fusée ne reste pas sur le pont
    const refresh = this.stale || near || this.wasNear;
    this.stale = false;
    this.wasNear = near;
    if (refresh) for (const light of this.lights) light.shadow.needsUpdate = true;
  }
}
