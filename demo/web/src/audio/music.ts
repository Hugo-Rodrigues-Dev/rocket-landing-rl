/**
 * La musique de la démo (et d'elle seule : la présentation et l'explorateur sont muets). Le teaser (show/teaser.ts)
 * en joue un extrait et cale ses coupes sur les mesures ; ici, on se contente de le jouer à la bonne position.
 *
 * Fichiers (facultatifs) : audio/music.mp3 et audio/music.json (tempo, temps, drops ; écrit par
 * demo/export/analyze_music.py). S'ils manquent, la démo tourne sans musique.
 *
 * Le morceau est décodé en mémoire et joué sur l'horloge audio, à l'échantillon près. Pendant qu'il joue, c'est lui
 * qui fait avancer le temps (main.ts) : image et musique ne peuvent pas dériver. On ne relance la lecture que sur un
 * saut, jamais sur une dérive : relancer à chaque image fait bégayer le morceau.
 */
import { fetchJson } from "../util/fetchJson";
import { live } from "./sound";

export interface Analysis {
  duration: number;
  bpm: number;
  bar0: number;
  drops: number[];
  energy: { rate: number; values: number[] };
}

const RESYNC = 0.5; // s : garde-fou ; normalement la lecture ne se relance que sur un saut
const FADE = 0.015; // s de fondu à chaque départ et arrêt : pas de clic
const LEVEL = 0.62;

/** Une lecture en cours : sa source, et où elle en était quand l'horloge audio valait `startedAt`. */
interface Voice {
  source: AudioBufferSourceNode;
  fade: GainNode;
  offset: number;
  startedAt: number;
}

export class Music {
  enabled = true;
  private readonly gain: GainNode;
  private voice: Voice | null = null;

  private constructor(
    private readonly ctx: BaseAudioContext,
    bus: AudioNode,
    readonly analysis: Analysis,
    private readonly buffer: AudioBuffer,
  ) {
    this.gain = new GainNode(ctx, { gain: LEVEL });
    this.gain.connect(bus);
  }

  /** La musique si ses deux fichiers sont là (morceau décodé en mémoire), sinon null. */
  static async load(ctx: BaseAudioContext, bus: AudioNode, base: string): Promise<Music | null> {
    try {
      const response = await fetch(`${base}audio/music.mp3`);
      if (!response.ok || !(response.headers.get("content-type") ?? "").startsWith("audio")) return null;
      const [buffer, analysis] = await Promise.all([
        response.arrayBuffer().then((data) => ctx.decodeAudioData(data)),
        fetchJson<Analysis>(`${base}audio/music.json`, "analyse de la musique"),
      ]);
      return analysis.drops.length ? new Music(ctx, bus, analysis, buffer) : null;
    } catch {
      return null; // pas de musique : la démo tourne sans
    }
  }

  /** Durée d'une mesure (s). */
  get bar(): number {
    return (4 * 60) / this.analysis.bpm;
  }

  setEnabled(on: boolean): void {
    this.enabled = on;
    if (!on) this.stop();
  }

  /**
   * `target` : position voulue dans le morceau (s) ; `playing` : la démo joue (vitesse normale) ; `engine` 0 … 1 :
   * la musique s'efface un peu sous le rugissement du moteur ; `jumped` : saut (barre de lecture, changement de mode) ;
   * `volume` 0 … 1 : entrée et sortie de l'extrait.
   */
  update(target: number, playing: boolean, engine: number, jumped: boolean, volume = 1): void {
    const audible = this.enabled && playing && live(this.ctx) && target >= 0 && target < this.buffer.duration;
    if (!audible) this.stop();
    else if (!this.voice || jumped || Math.abs(this.position() - target) > RESYNC) this.play(target);
    this.gain.gain.setTargetAtTime(LEVEL * volume * (1 - 0.3 * engine), this.ctx.currentTime, 0.05);
  }

  /** Vrai pendant que le morceau joue : le vol avance alors sur l'horloge audio. */
  get playing(): boolean {
    return this.voice !== null;
  }

  /** Position actuelle dans le morceau, d'après l'horloge audio. */
  private position(): number {
    const v = this.voice!;
    return v.offset + (this.ctx.currentTime - v.startedAt);
  }

  private play(offset: number): void {
    this.stop();
    const ctx = this.ctx;
    const now = ctx.currentTime;
    const source = new AudioBufferSourceNode(ctx, { buffer: this.buffer });
    const fade = new GainNode(ctx, { gain: 0 });
    fade.gain.setValueAtTime(0, now);
    fade.gain.linearRampToValueAtTime(1, now + FADE);
    source.connect(fade).connect(this.gain);
    source.start(now, offset);
    this.voice = { source, fade, offset, startedAt: now };
  }

  private stop(): void {
    const v = this.voice;
    if (!v) return;
    const now = this.ctx.currentTime;
    v.fade.gain.cancelScheduledValues(now);
    v.fade.gain.setValueAtTime(v.fade.gain.value, now);
    v.fade.gain.linearRampToValueAtTime(0, now + FADE);
    v.source.stop(now + FADE + 0.01);
    v.source.onended = () => v.fade.disconnect();
    this.voice = null;
  }
}
