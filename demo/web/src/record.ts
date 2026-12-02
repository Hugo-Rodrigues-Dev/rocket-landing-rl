/**
 * Export vidéo (demo/export/record_video.py) : la page ouverte avec `?record` ne tourne plus en temps réel. Le
 * script demande les images une à une ; chacune avance le temps d'exactement 1/fps, quelle que soit la durée de
 * son rendu, puis il en fait une capture d'écran (HUD compris).
 *
 * - Image : la scène, le HUD et la musique sont déjà pilotés par l'heure de lecture. Restent les transitions CSS
 *   (cartons, bilan) : on les met en pause et on fixe leur avancement sur l'heure de l'image.
 * - Son : le graphe du son (moteur, musique, limiteur) tourne dans un OfflineAudioContext, suspendu à chaque image ;
 *   chaque image règle le son à son heure exacte, puis le laisse calculer jusqu'à l'image suivante. À la fin, la
 *   piste est rendue en WAV, que le script récupère par morceaux.
 */

const SAMPLE_RATE = 48000;

export class Recorder {
  readonly ctx: OfflineAudioContext;
  private index = 0;
  private pending: Promise<void> | null = null;
  private rendering: Promise<AudioBuffer> | null = null;
  private readonly animationStart = new WeakMap<Animation, number>();
  private wav: Uint8Array | null = null;

  /** `seconds` : durée maximale de la piste son. */
  constructor(
    readonly fps: number,
    seconds: number,
  ) {
    this.ctx = new OfflineAudioContext({
      numberOfChannels: 2,
      length: Math.ceil((seconds + 1) * SAMPLE_RATE),
      sampleRate: SAMPLE_RATE,
    });
  }

  /** Une image : attend que le son en soit au même instant, dessine (`draw(dt, heure)`), puis laisse le son avancer. */
  async step(draw: (dt: number, time: number) => void): Promise<void> {
    if (this.pending) await this.pending;
    const time = this.index / this.fps;
    draw(1 / this.fps, time);
    this.syncAnimations(time);
    this.index++;
    this.pending = this.ctx.suspend(this.index / this.fps);
    if (this.rendering) void this.ctx.resume();
    else this.rendering = this.ctx.startRendering();
  }

  /** Termine le son : piste WAV de `seconds`, fondu sur les `fadeOut` dernières secondes. Rend sa taille en octets. */
  async finish(seconds: number, fadeOut: number): Promise<number> {
    if (this.pending) await this.pending;
    if (!this.rendering) this.rendering = this.ctx.startRendering();
    else void this.ctx.resume();
    const buffer = await this.rendering;
    this.wav = encodeWav(buffer, Math.min(buffer.length, Math.round(seconds * buffer.sampleRate)), fadeOut);
    return this.wav.length;
  }

  /** Un morceau du WAV, en base64. */
  chunk(start: number, length: number): string {
    const bytes = this.wav!.subarray(start, start + length);
    let text = "";
    for (let i = 0; i < bytes.length; i += 0x8000) text += String.fromCharCode(...bytes.subarray(i, i + 0x8000));
    return btoa(text);
  }

  /** Transitions et animations CSS en pause, avancées selon l'heure de l'image plutôt que l'horloge murale. */
  private syncAnimations(time: number): void {
    for (const animation of document.getAnimations()) {
      let start = this.animationStart.get(animation);
      if (start === undefined) {
        start = time;
        this.animationStart.set(animation, start);
        animation.pause();
      }
      animation.currentTime = (time - start) * 1000;
    }
  }
}

/** WAV PCM 16 bits des `length` premiers échantillons, avec un fondu de fin. */
function encodeWav(buffer: AudioBuffer, length: number, fadeOut: number): Uint8Array {
  const channels = buffer.numberOfChannels;
  const rate = buffer.sampleRate;
  const out = new DataView(new ArrayBuffer(44 + length * channels * 2));
  const text = (offset: number, s: string) => [...s].forEach((c, i) => out.setUint8(offset + i, c.charCodeAt(0)));
  text(0, "RIFF");
  out.setUint32(4, 36 + length * channels * 2, true);
  text(8, "WAVE");
  text(12, "fmt ");
  out.setUint32(16, 16, true);
  out.setUint16(20, 1, true); // PCM
  out.setUint16(22, channels, true);
  out.setUint32(24, rate, true);
  out.setUint32(28, rate * channels * 2, true);
  out.setUint16(32, channels * 2, true);
  out.setUint16(34, 16, true);
  text(36, "data");
  out.setUint32(40, length * channels * 2, true);
  const data = Array.from({ length: channels }, (_, c) => buffer.getChannelData(c));
  const fadeStart = length - fadeOut * rate;
  for (let i = 0; i < length; i++) {
    const x = fadeOut > 0 ? Math.min(1, Math.max(0, (i - fadeStart) / (fadeOut * rate))) : 0;
    const gain = 1 - x * x * (3 - 2 * x);
    for (let c = 0; c < channels; c++) {
      const v = Math.max(-1, Math.min(1, data[c][i] * gain));
      out.setInt16(44 + (i * channels + c) * 2, Math.round(v * 32767), true);
    }
  }
  return new Uint8Array(out.buffer);
}
