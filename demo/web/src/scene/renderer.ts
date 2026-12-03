/**
 * Rendu : WebGL en HDR (ACES), anticrénelage MSAA, post-traitement : halo lumineux (flamme, projecteurs) et
 * étalonnage cinéma.
 */
import {
  ACESFilmicToneMapping,
  HalfFloatType,
  PCFShadowMap,
  SRGBColorSpace,
  Vector2,
  WebGLRenderer,
  WebGLRenderTarget,
  type PerspectiveCamera,
  type Scene,
} from "three";
import { EffectComposer } from "three/addons/postprocessing/EffectComposer.js";
import { OutputPass } from "three/addons/postprocessing/OutputPass.js";
import { RenderPass } from "three/addons/postprocessing/RenderPass.js";
import { ShaderPass } from "three/addons/postprocessing/ShaderPass.js";
import { UnrealBloomPass } from "three/addons/postprocessing/UnrealBloomPass.js";

/**
 * Étalonnage « cinéma », en une passe, après la conversion d'affichage : légère aberration chromatique vers les
 * bords, ombres tirées vers le bleu-vert et hautes lumières vers l'orangé (split toning), contraste en S doux,
 * vignettage et grain fin animé. Le teaser pousse chaque réglage (`setCinematic`) et cale le vignettage sur l'image
 * visible entre ses bandes noires.
 */
const CinemaShader = {
  uniforms: {
    tDiffuse: { value: null },
    uTime: { value: 0 },
    uVignette: { value: 0.32 },
    uGrain: { value: 0.03 },
    uContrast: { value: 0.28 },
    uAberration: { value: 0.0035 },
    uBand: { value: 1 },
    uFade: { value: 0 },
  },
  vertexShader: /* glsl */ `
    varying vec2 vUv;
    void main() { vUv = uv; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }`,
  fragmentShader: /* glsl */ `
    uniform sampler2D tDiffuse;
    uniform float uTime;
    uniform float uVignette;
    uniform float uGrain;
    uniform float uContrast;
    uniform float uAberration;
    uniform float uBand;      // part de la hauteur visible (bandes noires du teaser)
    uniform float uFade;      // fondu au noir (0 … 1)
    varying vec2 vUv;
    float hash(vec2 p) { return fract(sin(dot(p, vec2(12.9898, 78.233))) * 43758.5453); }
    void main() {
      vec2 d = vUv - 0.5;
      float r2 = dot(vec2(d.x, d.y / uBand), vec2(d.x, d.y / uBand)); // 0,5 au bord de l'image visible
      // aberration chromatique : quasi nulle au centre, discrète dans les coins
      vec2 shift = d * uAberration * r2 * 4.0;
      vec3 c = vec3(texture2D(tDiffuse, vUv + shift).r, texture2D(tDiffuse, vUv).g, texture2D(tDiffuse, vUv - shift).b);
      float luma = dot(c, vec3(0.2126, 0.7152, 0.0722));
      // split toning : ombres bleu-vert, hautes lumières orangées
      c += vec3(-0.012, 0.01, 0.028) * (1.0 - smoothstep(0.0, 0.45, luma));
      c += vec3(0.03, 0.012, -0.022) * smoothstep(0.45, 1.0, luma);
      // contraste en S doux autour du gris moyen
      c = mix(c, c * c * (3.0 - 2.0 * c), uContrast);
      // vignettage
      c *= 1.0 - uVignette * smoothstep(0.2, 0.8, r2 * 2.2);
      // grain fin, plus visible dans les tons moyens
      float grain = hash(vUv * vec2(1920.0, 1080.0) + fract(uTime * 7.31) * 113.0) - 0.5;
      c += grain * uGrain * (1.0 - abs(luma - 0.5) * 1.4);
      c *= 1.0 - uFade;
      gl_FragColor = vec4(clamp(c, 0.0, 1.0), 1.0);
    }`,
};

export class Renderer {
  readonly gl: WebGLRenderer;
  private readonly composer: EffectComposer;
  private readonly cinema: ShaderPass;
  private readonly bloom: UnrealBloomPass;

  constructor(container: HTMLElement, scene: Scene, camera: PerspectiveCamera) {
    this.gl = new WebGLRenderer({ antialias: false, powerPreference: "high-performance" });
    this.gl.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    this.gl.setSize(window.innerWidth, window.innerHeight);
    this.gl.outputColorSpace = SRGBColorSpace;
    this.gl.toneMapping = ACESFilmicToneMapping;
    this.gl.toneMappingExposure = 0.74; // heure dorée : lumière plus basse, on ouvre un peu
    this.gl.shadowMap.enabled = true;
    this.gl.shadowMap.type = PCFShadowMap;
    container.appendChild(this.gl.domElement);

    // Cible HDR multi-échantillonnée avant le post-traitement : MSAA ×4, ×2 sur les écrans haute densité (pixels
    // deux fois plus petits : deux échantillons suffisent, et la passe principale coûte deux fois moins de mémoire).
    const size = this.gl.getDrawingBufferSize(new Vector2());
    const target = new WebGLRenderTarget(size.x, size.y, { type: HalfFloatType, samples: this.gl.getPixelRatio() >= 2 ? 2 : 4 });
    this.composer = new EffectComposer(this.gl, target);
    this.composer.addPass(new RenderPass(scene, camera));
    // halo serré et discret, seuil HDR haut : seuls le cœur de la flamme et l'impact sur le pont brillent, pas les
    // reflets du soleil sur les métaux
    this.bloom = new UnrealBloomPass(new Vector2(size.x / 2, size.y / 2), 0.35, 0.25, 6.0);
    this.composer.addPass(this.bloom);
    this.composer.addPass(new OutputPass());
    this.cinema = new ShaderPass(CinemaShader);
    this.composer.addPass(this.cinema);
    // Fournie, la cible fixe la taille en pixels physiques : on repasse en taille CSS × densité.
    this.composer.setSize(window.innerWidth, window.innerHeight);

    window.addEventListener("resize", () => {
      camera.aspect = window.innerWidth / window.innerHeight;
      camera.updateProjectionMatrix();
      this.gl.setSize(window.innerWidth, window.innerHeight);
      this.composer.setSize(window.innerWidth, window.innerHeight);
    });
  }

  /**
   * Teaser : étalonnage poussé (contraste, grain, aberration, vignettage serré), halo plus fort et plus large autour
   * de la flamme, du feu et des projecteurs ; `band` : part de la hauteur visible entre les bandes.
   */
  setCinematic(on: boolean, band = 1): void {
    const u = this.cinema.uniforms;
    u.uVignette.value = on ? 0.55 : 0.32;
    u.uGrain.value = on ? 0.055 : 0.03;
    u.uContrast.value = on ? 0.42 : 0.28;
    u.uAberration.value = on ? 0.007 : 0.0035;
    u.uBand.value = on ? band : 1;
    this.bloom.strength = on ? 0.55 : 0.35;
    this.bloom.radius = on ? 0.45 : 0.25;
    this.bloom.threshold = 6.0; // plus bas, le soleil voile l'image : seuls la flamme, le feu et les projecteurs
  }

  /** Fondu au noir (0 : image, 1 : noir) : ouverture et fin du spectacle. */
  setFade(fade: number): void {
    this.cinema.uniforms.uFade.value = fade;
  }

  /** `time` (s) anime le grain ; l'enregistrement donne l'heure de l'image. */
  render(time = performance.now() / 1000): void {
    this.cinema.uniforms.uTime.value = time;
    this.composer.render();
  }
}
