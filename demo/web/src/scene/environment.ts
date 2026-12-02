/**
 * Le décor : ciel physique (Sky), éclairage d'environnement tiré du ciel, soleil avec ombres douces, mer (ocean.ts),
 * et une brume d'horizon commune aux trois.
 *
 * La brume est la clé d'un horizon crédible : sa couleur est mesurée dans le ciel lui-même, juste au-dessus de
 * l'horizon, et sert partout (bas du ciel, mer, objets). Sans cela, la mer s'embrume vers une couleur et le ciel
 * reste d'une autre : on voit une ligne nette au lieu d'un fondu.
 *
 * Coordonnées de Three.js ici (y vers le haut) ; la mer est au niveau z = 0 de la physique, donc y = 0.
 */
import {
  Color,
  DirectionalLight,
  FloatType,
  FogExp2,
  MathUtils,
  PerspectiveCamera,
  PMREMGenerator,
  Scene,
  Vector3,
  WebGLRenderTarget,
  type Object3D,
  type PointLight,
  type WebGLRenderer,
} from "three";
import { Sky } from "three/addons/objects/Sky.js";
import { Ocean, type SkyGradient } from "./ocean";

const FOG_DENSITY = 0.00034; // brouillard exponentiel² : ~10 % à 1 km, ~65 % à 3 km, opaque à l'horizon
// Heure dorée, quelques minutes avant le coucher : soleil bas et chaud, placé devant la caméra de poursuite
// (azimut 222°, regard vers ~48°) et décalé de ~32° sur le côté, juste hors du cadre. Contre-jour : liseré doré sur la
// fusée, ombres longues sur le pont, chemin de reflets sur la mer vers la caméra ; le côté à l'ombre reste bleu (ciel).
const SUN_ELEVATION = 5; // degrés au-dessus de l'horizon
const SUN_AZIMUTH = 80; // degrés, autour de la verticale
const SUN_COLOR = 0xffb67c;
const SUN_INTENSITY = 3.6;

export class Environment {
  private readonly sun: DirectionalLight;
  private readonly sunDirection = new Vector3();
  private readonly ocean: Ocean;

  constructor(scene: Scene, renderer: WebGLRenderer) {
    const phi = MathUtils.degToRad(90 - SUN_ELEVATION);
    const theta = MathUtils.degToRad(SUN_AZIMUTH);
    this.sunDirection.setFromSphericalCoords(1, phi, theta);

    const sky = new Sky();
    sky.scale.setScalar(20000);
    const u = sky.material.uniforms;
    // air un peu chargé : ciel plus chaud près du soleil, halo de Mie marqué, bleu plus profond à l'opposé
    u.turbidity.value = 5.5;
    u.rayleigh.value = 2.1;
    u.mieCoefficient.value = 0.005;
    u.mieDirectionalG.value = 0.86;
    u.sunPosition.value.copy(this.sunDirection);

    // Couleurs du ciel (sans nuages), mesurées une fois : dégradé des reflets de la mer et couleur de la brume.
    const gradient = measureSky(renderer, sky, SUN_AZIMUTH);
    const haze = gradient.horizon.clone();
    hazeTheSky(sky, haze);

    // Éclairage d'environnement (reflets, lumière ambiante) calculé une fois depuis le ciel embrumé.
    const pmrem = new PMREMGenerator(renderer);
    const skyScene = new Scene();
    skyScene.add(sky);
    scene.environment = pmrem.fromScene(skyScene, 0.02).texture;
    scene.environmentIntensity = 0.85;
    pmrem.dispose();
    scene.add(sky);

    scene.fog = new FogExp2(haze, FOG_DENSITY);

    this.sun = new DirectionalLight(SUN_COLOR, SUN_INTENSITY);
    this.sun.castShadow = true;
    this.sun.shadow.mapSize.set(2048, 2048); // 2,7 cm par texel sur 56 m, adouci par le filtrage
    const cam = this.sun.shadow.camera;
    cam.left = cam.bottom = -28;
    cam.right = cam.top = 28;
    cam.near = 1;
    cam.far = 500;
    this.sun.shadow.bias = -0.0002;
    this.sun.shadow.normalBias = 0.05; // soleil rasant : un peu plus de marge contre l'acné d'ombre
    this.sun.shadow.radius = 3;
    scene.add(this.sun, this.sun.target);

    this.ocean = new Ocean({
      sunDirection: this.sunDirection,
      sunRadiance: new Color(SUN_COLOR).multiplyScalar(SUN_INTENSITY),
      sky: gradient,
      haze,
      fogDensity: FOG_DENSITY,
    });
    scene.add(this.ocean.mesh);
  }

  /** Demi-côté de la coque de la barge (rig.json), pour l'écume. */
  setHullHalf(half: number): void {
    this.ocean.setHullHalf(half);
  }

  /** Centre la zone d'ombre du soleil sur `focus` (coordonnées Three.js) et fait vivre la mer autour de la caméra. */
  update(dt: number, focus: Vector3, camera: Vector3, barge: Object3D, flameLight: PointLight): void {
    this.sun.target.position.copy(focus);
    this.sun.position.copy(focus).addScaledVector(this.sunDirection, 200);
    this.ocean.update(dt, camera, barge, flameLight);
  }
}

/**
 * Rend le ciel dans une petite cible flottante (linéaire, sans tone mapping) à quelques hauteurs, sur trois
 * directions éloignées du soleil (sa lueur, très forte, est ajoutée à part par la mer), et en fait la moyenne.
 * Les nuages sont masqués le temps de la mesure.
 */
function measureSky(renderer: WebGLRenderer, sky: Sky, sunAzimuth: number): SkyGradient {
  const size = 8;
  const target = new WebGLRenderTarget(size, size, { type: FloatType });
  const camera = new PerspectiveCamera(6, 1, 1, 50000);
  const scene = new Scene();
  scene.add(sky);
  const uniforms = sky.material.uniforms;
  const coverage = uniforms.cloudCoverage.value;
  uniforms.cloudCoverage.value = 0;

  const pixels = new Float32Array(size * size * 4);
  const previous = renderer.getRenderTarget();
  const sample = (elevationDeg: number): Color => {
    const sum = new Color(0, 0, 0);
    const azimuths = [90, 180, 270].map((a) => sunAzimuth + a); // loin du soleil : sa lueur est ajoutée à part
    for (const az of azimuths) {
      const dir = new Vector3().setFromSphericalCoords(1, MathUtils.degToRad(90 - elevationDeg), MathUtils.degToRad(az));
      camera.lookAt(dir);
      renderer.setRenderTarget(target);
      renderer.render(scene, camera);
      renderer.readRenderTargetPixels(target, 0, 0, size, size, pixels);
      for (let i = 0; i < size * size; i++) {
        sum.r += pixels[4 * i];
        sum.g += pixels[4 * i + 1];
        sum.b += pixels[4 * i + 2];
      }
    }
    return sum.multiplyScalar(1 / (azimuths.length * size * size));
  };
  const gradient: SkyGradient = { horizon: sample(1.5), low: sample(10), mid: sample(32), zenith: sample(75) };
  renderer.setRenderTarget(previous);
  target.dispose();
  uniforms.cloudCoverage.value = coverage;
  scene.remove(sky);
  return gradient; // linéaire, l'espace de travail des Color de Three.js
}

/** Le bas du ciel se fond dans la brume (même couleur que celle de la mer et des objets au loin). */
function hazeTheSky(sky: Sky, haze: Color): void {
  const material = sky.material;
  material.uniforms.uHaze = { value: new Color().copy(haze) };
  material.onBeforeCompile = (shader) => {
    shader.uniforms.uHaze = material.uniforms.uHaze;
    shader.fragmentShader = shader.fragmentShader
      .replace("uniform float time;", "uniform float time;\nuniform vec3 uHaze;")
      .replace(
        "gl_FragColor = vec4( texColor, 1.0 );",
        `gl_FragColor = vec4( texColor, 1.0 );
        // hautes lumières compressées (soleil et halo de Mie) : le halo lumineux du rendu ne s'étale plus sur tout
        // le cadre au coucher du soleil ; le disque reste au-dessus du seuil, il garde un petit éclat
        float peak = max( max( gl_FragColor.r, gl_FragColor.g ), gl_FragColor.b );
        if ( peak > 4.0 ) gl_FragColor.rgb *= ( 4.0 + log( 1.0 + peak - 4.0 ) ) / peak;
        // brume : opaque sous l'horizon, elle s'éclaircit jusqu'à ~6° au-dessus
        gl_FragColor.rgb = mix( gl_FragColor.rgb, uHaze, 1.0 - smoothstep( -0.01, 0.1, direction.y ) );`,
      );
  };
  material.needsUpdate = true;
}
