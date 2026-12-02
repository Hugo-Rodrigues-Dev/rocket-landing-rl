/**
 * Le son de la scène, entièrement synthétisé (Web Audio, aucun fichier) :
 *
 * - le moteur : avant tout le crépitement des ondes de choc du jet (rafales d'impulsions en « N », gros « pops »),
 *   puis un rugissement saturé (bruit rose passé dans une distorsion douce : le grain déchiré) et un grondement
 *   grave ; rugissement et grondement tremblent (battement d'amplitude sous 40 Hz). Tout suit la poussée affichée
 *   par la flamme (même inertie que l'image) ; quand le jet frappe le pont, le grave et le crépitement redoublent.
 *   L'ambiance de la mer s'efface sous le moteur ;
 * - l'allumage : un « whoomp » (bruit filtré qui se referme et coup sourd) ; les coupures de 0,1 s de la politique,
 *   amorties par l'inertie, ne déclenchent rien ;
 * - les RCS : sifflements d'azote, selon l'activité des tuyères ;
 * - le contact : coup sourd dans la coque et résonances métalliques, selon la vitesse d'impact ;
 * - l'ambiance : houle et vent, non spatialisés.
 *
 * Spatialisation : la source est placée à la tuyère (HRTF), l'auditeur à la caméra. Le son arrive avec le retard de
 * la vitesse du son (343 m/s) — d'où un léger effet Doppler quand la distance change — et perd ses aigus avec la
 * distance (absorption de l'air).
 *
 * Le contexte audio ne démarre qu'après un geste de l'utilisateur (règle des navigateurs) : `start()`. Pour
 * l'export vidéo, le même graphe tourne dans un OfflineAudioContext que l'enregistrement avance image par image.
 */
import type { Camera, Vector3 } from "three";
import { brownNoise, crackleNoise, flutterNoise, pinkNoise, whiteNoise } from "./noise";

const SPEED_OF_SOUND = 343; // m/s

/** Le contexte produit du son : en direct une fois débloqué ; hors ligne (export vidéo), toujours. */
export function live(ctx: BaseAudioContext): boolean {
  return ctx instanceof OfflineAudioContext || ctx.state === "running";
}

/** Courbe de distorsion douce (tanh normalisée) ; `drive` règle la saturation. */
function saturation(drive: number): Float32Array<ArrayBuffer> {
  const n = 1024;
  const curve = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const x = (i / (n - 1)) * 2 - 1;
    curve[i] = Math.tanh(drive * x) / Math.tanh(drive);
  }
  return curve;
}

interface Noises {
  brown: AudioBuffer;
  pink: AudioBuffer;
  white: AudioBuffer;
  crackle: AudioBuffer;
}

/** Ce que la scène dit au son à chaque image. */
export interface SoundFrame {
  camera: Camera;
  /** Sortie de la tuyère, coordonnées monde. */
  nozzle: Vector3;
  /** Poussée affichée (0 … 1, avec l'inertie de la flamme). */
  thrust: number;
  /** Le jet frappe le pont (0 … 1). */
  impingement: number;
  /** Activité des RCS (0 … 1). */
  rcs: number;
  /** Lecture en cours (pause : moteur et bruitages se taisent, l'ambiance reste). */
  playing: boolean;
}

export class SoundEngine {
  readonly ctx: BaseAudioContext;
  /** Bus de la musique (music.ts s'y branche) : passe par le même limiteur que le reste. */
  readonly musicBus: GainNode;
  private readonly master: GainNode;
  private readonly sfx: GainNode;
  private readonly noises: Noises;
  // moteur
  private readonly rumble: GainNode;
  private readonly roar: GainNode;
  private readonly crackle: GainNode;
  private readonly hiss: GainNode;
  private readonly rcsHiss: GainNode;
  /** Profondeur du battement, ajoutée aux gains du rugissement et du grondement. */
  private readonly flutter: GainNode;
  private readonly air: BiquadFilterNode;
  private readonly delay: DelayNode;
  private readonly panner: PannerNode;
  /** Entrée de la source spatialisée : bruitages ponctuels au même endroit que le moteur. */
  private readonly emitter: GainNode;
  private turbulence = 0;
  private started = false;
  private wasIgnited = false;
  enabled = true;

  constructor(ctx: BaseAudioContext = new AudioContext({ latencyHint: "interactive" })) {
    this.ctx = ctx;
    this.noises = {
      brown: brownNoise(ctx, 7.3),
      pink: pinkNoise(ctx, 8.1),
      white: whiteNoise(ctx, 5.7),
      crackle: crackleNoise(ctx, 9.7),
    };

    // sortie : limiteur doux, pour que le jet au contact du pont ne sature jamais
    const limiter = ctx.createDynamicsCompressor();
    limiter.threshold.value = -10;
    limiter.knee.value = 8;
    limiter.ratio.value = 8;
    limiter.attack.value = 0.003;
    limiter.release.value = 0.25;
    this.master = ctx.createGain();
    this.master.gain.value = 0.9;
    this.master.connect(limiter).connect(ctx.destination);
    this.sfx = ctx.createGain();
    this.sfx.connect(this.master);
    this.musicBus = ctx.createGain();
    this.musicBus.connect(this.master);

    // chaîne spatiale : source → absorption de l'air → retard (vitesse du son) → panoramique HRTF
    this.emitter = ctx.createGain();
    this.air = ctx.createBiquadFilter();
    this.air.type = "lowpass";
    this.air.frequency.value = 16000;
    this.delay = ctx.createDelay(1.0);
    this.panner = new PannerNode(ctx, {
      panningModel: "HRTF",
      distanceModel: "inverse",
      refDistance: 12,
      rolloffFactor: 1,
      maxDistance: 2000,
    });
    this.emitter.connect(this.air).connect(this.delay).connect(this.panner).connect(this.sfx);

    // voix du moteur
    this.crackle = this.layer(this.noises.crackle, [["highpass", 250, 0.7]]);
    this.roar = this.layer(this.noises.pink, [["highpass", 90, 0.7], ["lowpass", 3800, 0.6]], 3.5);
    this.rumble = this.layer(this.noises.brown, [["lowpass", 110, 0.8]], 1.5);
    this.hiss = this.layer(this.noises.white, [["highpass", 4500, 0.7]]);
    this.rcsHiss = this.layer(this.noises.white, [["bandpass", 4200, 1.2]]);
    // battement : bruit très grave qui fait trembler rugissement et grondement
    const flutter = new AudioBufferSourceNode(ctx, { buffer: flutterNoise(ctx, 6.3), loop: true });
    this.flutter = new GainNode(ctx, { gain: 0 });
    flutter.connect(this.flutter);
    this.flutter.connect(this.roar.gain);
    this.flutter.connect(this.rumble.gain);
    flutter.start(0, Math.random() * 6);

    this.ambience();
    if (ctx instanceof AudioContext) this.watchVisibility(ctx);
  }

  /** Après un geste de l'utilisateur : le navigateur autorise alors le son. */
  start(): void {
    this.started = true;
    const ctx = this.ctx;
    if (ctx instanceof AudioContext && ctx.state !== "running" && !document.hidden) void ctx.resume();
  }

  /** Onglet masqué : tout se tait (un onglet oublié ne joue pas en double) ; reprise au retour. */
  private watchVisibility(ctx: AudioContext): void {
    document.addEventListener("visibilitychange", () => {
      if (document.hidden) void ctx.suspend();
      else if (this.started) void ctx.resume();
    });
  }

  setEnabled(on: boolean): void {
    this.enabled = on;
    this.sfx.gain.setTargetAtTime(on ? 1 : 0, this.ctx.currentTime, 0.08);
    this.ambienceGain?.gain.setTargetAtTime(on ? 1 : 0, this.ctx.currentTime, 0.2);
  }

  /**
   * Une boucle de bruit, passée dans une suite de filtres puis, si `drive` > 0, dans une distorsion douce
   * (tanh : le grain saturé d'un moteur), vers la source spatialisée. Rend le gain de la couche (0 au départ).
   */
  private layer(buffer: AudioBuffer, filters: [BiquadFilterType, number, number][], drive = 0): GainNode {
    const ctx = this.ctx;
    const source = new AudioBufferSourceNode(ctx, { buffer, loop: true });
    let node: AudioNode = source;
    for (const [type, frequency, Q] of filters) node = node.connect(new BiquadFilterNode(ctx, { type, frequency, Q }));
    if (drive > 0) node = node.connect(new WaveShaperNode(ctx, { curve: saturation(drive), oversample: "2x" }));
    const out = new GainNode(ctx, { gain: 0 });
    node.connect(out).connect(this.emitter);
    source.start(0, Math.random() * buffer.duration); // départs décalés : jamais deux fois la même phrase
    return out;
  }

  private ambienceGain?: GainNode;

  /** Houle (grave, lentes respirations) et vent (médium qui ondule), hors spatialisation. */
  private ambience(): void {
    const ctx = this.ctx;
    this.ambienceGain = new GainNode(ctx, { gain: 1 });
    this.ambienceGain.connect(this.master);
    const swell = (buffer: AudioBuffer, filters: [BiquadFilterType, number, number][], level: number, lfo: number) => {
      const source = new AudioBufferSourceNode(ctx, { buffer, loop: true });
      let node: AudioNode = source;
      for (const [type, frequency, Q] of filters) node = node.connect(new BiquadFilterNode(ctx, { type, frequency, Q }));
      const gain = new GainNode(ctx, { gain: level });
      const mod = new OscillatorNode(ctx, { frequency: lfo });
      const depth = new GainNode(ctx, { gain: level * 0.6 });
      mod.connect(depth).connect(gain.gain);
      node.connect(gain).connect(this.ambienceGain!);
      source.start(0, Math.random() * buffer.duration);
      mod.start();
    };
    swell(this.noises.brown, [["lowpass", 500, 0.5]], 0.07, 0.11); // houle contre la coque
    swell(this.noises.pink, [["bandpass", 900, 0.4]], 0.018, 0.07); // vent
    swell(this.noises.white, [["highpass", 5000, 0.5]], 0.006, 0.13); // embruns
  }

  update(dt: number, f: SoundFrame): void {
    const ctx = this.ctx;
    if (!live(ctx)) return;
    const now = ctx.currentTime;
    const tc = 0.04; // constante de temps des réglages : pas de clics

    // auditeur à la caméra
    const l = ctx.listener;
    const cam = f.camera;
    cam.updateMatrixWorld();
    const e = cam.matrixWorld.elements;
    l.positionX.setTargetAtTime(e[12], now, tc);
    l.positionY.setTargetAtTime(e[13], now, tc);
    l.positionZ.setTargetAtTime(e[14], now, tc);
    l.forwardX.setTargetAtTime(-e[8], now, tc);
    l.forwardY.setTargetAtTime(-e[9], now, tc);
    l.forwardZ.setTargetAtTime(-e[10], now, tc);
    l.upX.setTargetAtTime(e[4], now, tc);
    l.upY.setTargetAtTime(e[5], now, tc);
    l.upZ.setTargetAtTime(e[6], now, tc);

    // source à la tuyère ; retard de propagation et absorption de l'air selon la distance
    this.panner.positionX.setTargetAtTime(f.nozzle.x, now, tc);
    this.panner.positionY.setTargetAtTime(f.nozzle.y, now, tc);
    this.panner.positionZ.setTargetAtTime(f.nozzle.z, now, tc);
    const distance = Math.hypot(f.nozzle.x - e[12], f.nozzle.y - e[13], f.nozzle.z - e[14]);
    this.delay.delayTime.setTargetAtTime(Math.min(0.95, distance / SPEED_OF_SOUND), now, 0.15);
    this.air.frequency.setTargetAtTime(Math.max(1800, 16000 * Math.exp(-distance / 140)), now, tc);

    // voix du moteur : tout suit la poussée affichée ; le rugissement respire (turbulence, marche aléatoire)
    const on = f.playing ? f.thrust : 0;
    const hit = f.playing ? f.impingement * on : 0;
    this.turbulence += (Math.random() - 0.5) * dt * 6 - this.turbulence * dt * 3;
    const breath = 1 + 0.25 * Math.max(-1, Math.min(1, this.turbulence));
    this.crackle.gain.setTargetAtTime(0.95 * on + 0.7 * hit, now, tc);
    this.roar.gain.setTargetAtTime((0.32 * on + 0.25 * hit) * breath, now, tc);
    this.rumble.gain.setTargetAtTime(0.55 * on + 0.6 * hit, now, tc);
    this.flutter.gain.setTargetAtTime(0.35 * on, now, tc); // le tremblement suit la poussée
    this.hiss.gain.setTargetAtTime(0.05 * on, now, tc);
    // la mer s'efface sous le moteur
    this.ambienceGain?.gain.setTargetAtTime(this.enabled ? 1 - 0.85 * Math.min(1, on + hit) : 0, now, 0.3);
    this.rcsHiss.gain.setTargetAtTime(f.playing ? 0.35 * f.rcs : 0, now, 0.02);

    // allumage
    const ignited = on > 0.3;
    if (ignited && !this.wasIgnited) this.ignition();
    this.wasIgnited = ignited;
  }

  /** « Whoomp » d'allumage : bruit qui se referme (4 kHz → 250 Hz) et coup sourd. */
  private ignition(): void {
    const ctx = this.ctx;
    const t = ctx.currentTime;
    const source = new AudioBufferSourceNode(ctx, { buffer: this.noises.pink });
    const filter = new BiquadFilterNode(ctx, { type: "lowpass", Q: 1.2, frequency: 4000 });
    filter.frequency.setValueAtTime(4000, t);
    filter.frequency.exponentialRampToValueAtTime(250, t + 0.5);
    const gain = new GainNode(ctx, { gain: 0 });
    gain.gain.setValueAtTime(0, t);
    gain.gain.linearRampToValueAtTime(0.9, t + 0.015);
    gain.gain.exponentialRampToValueAtTime(0.001, t + 0.6);
    source.connect(filter).connect(gain).connect(this.emitter);
    source.start(t, Math.random() * 4, 0.7);
    this.thump(55, 28, 0.35, 0.8);
  }

  /** Coup sourd : sinus dont la hauteur tombe, attaque immédiate. */
  private thump(from: number, to: number, duration: number, level: number): void {
    const ctx = this.ctx;
    const t = ctx.currentTime;
    const osc = new OscillatorNode(ctx, { frequency: from });
    osc.frequency.exponentialRampToValueAtTime(to, t + duration);
    const gain = new GainNode(ctx, { gain: level });
    gain.gain.exponentialRampToValueAtTime(0.001, t + duration);
    osc.connect(gain).connect(this.emitter);
    osc.start(t);
    osc.stop(t + duration + 0.05);
  }

  /** Explosion : souffle grave, grondement qui roule et s'éteint, crépitement du feu. */
  explosion(): void {
    if (!live(this.ctx) || !this.enabled) return;
    const ctx = this.ctx;
    const t = ctx.currentTime;
    this.thump(48, 18, 1.6, 1.4);
    const burst = (buffer: AudioBuffer, from: number, to: number, level: number, decay: number) => {
      const source = new AudioBufferSourceNode(ctx, { buffer, loop: true });
      const filter = new BiquadFilterNode(ctx, { type: "lowpass", Q: 0.7, frequency: from });
      filter.frequency.setValueAtTime(from, t);
      filter.frequency.exponentialRampToValueAtTime(to, t + decay);
      const gain = new GainNode(ctx, { gain: 0 });
      gain.gain.setValueAtTime(0, t);
      gain.gain.linearRampToValueAtTime(level, t + 0.01);
      gain.gain.exponentialRampToValueAtTime(0.001, t + decay);
      source.connect(filter).connect(gain).connect(this.emitter);
      source.start(t, Math.random() * 3);
      source.stop(t + decay + 0.1);
    };
    burst(this.noises.brown, 1400, 60, 2.2, 4.5); // grondement
    burst(this.noises.pink, 6000, 300, 0.9, 1.2); // déchirement
    burst(this.noises.crackle, 5000, 900, 0.8, 3.5); // le feu
  }

  /** Gerbe d'eau : impact sourd et bruissement des gouttes qui retombent. */
  splash(): void {
    if (!live(this.ctx) || !this.enabled) return;
    const ctx = this.ctx;
    const t = ctx.currentTime;
    this.thump(80, 40, 0.4, 0.7);
    const source = new AudioBufferSourceNode(ctx, { buffer: this.noises.white, loop: true });
    const filter = new BiquadFilterNode(ctx, { type: "bandpass", frequency: 1800, Q: 0.6 });
    const gain = new GainNode(ctx, { gain: 0 });
    gain.gain.setValueAtTime(0, t);
    gain.gain.linearRampToValueAtTime(0.7, t + 0.03);
    gain.gain.setTargetAtTime(0.25, t + 0.1, 0.3);
    gain.gain.setTargetAtTime(0, t + 1.2, 0.5);
    source.connect(filter).connect(gain).connect(this.emitter);
    source.start(t, Math.random() * 3);
    source.stop(t + 4);
  }

  /** Contact avec le pont : coup dans la coque et résonances métalliques ; `strength` 0 … 1 selon l'impact. */
  touchdown(strength: number): void {
    if (!live(this.ctx) || !this.enabled) return;
    const ctx = this.ctx;
    const t = ctx.currentTime;
    const s = Math.min(1, Math.max(0.2, strength));
    this.thump(70, 32, 0.6, 0.9 * s);
    for (const [frequency, decay] of [
      [380, 0.9],
      [910, 0.6],
      [1730, 0.4],
      [2650, 0.25],
    ]) {
      const source = new AudioBufferSourceNode(ctx, { buffer: this.noises.white });
      const ring = new BiquadFilterNode(ctx, { type: "bandpass", frequency, Q: 28 });
      const gain = new GainNode(ctx, { gain: 0 });
      gain.gain.setValueAtTime(0, t);
      gain.gain.linearRampToValueAtTime(2.2 * s, t + 0.004);
      gain.gain.exponentialRampToValueAtTime(0.001, t + decay * (0.6 + 0.6 * s));
      source.connect(ring).connect(gain).connect(this.emitter);
      source.start(t, Math.random() * 4, decay * 1.3);
    }
  }
}
