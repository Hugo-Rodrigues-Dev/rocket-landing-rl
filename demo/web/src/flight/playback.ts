/** L'horloge de lecture : temps du vol, vitesse, pause, déplacement dans le vol. */
export class Playback {
  time = 0;
  speed = 1;
  playing = true;
  /** Vrai à l'image qui suit un saut (retour en arrière, déplacement) : les effets repartent de zéro. */
  jumped = true;
  private start = 0;
  private end = 0;

  reset(start: number, end: number): void {
    this.start = start;
    this.end = end;
    this.time = start;
    this.playing = true;
    this.jumped = true;
  }

  get finished(): boolean {
    return this.time >= this.end;
  }

  get progress(): number {
    return this.end > this.start ? (this.time - this.start) / (this.end - this.start) : 0;
  }

  /** Avance d'un pas réel `dt` (s) ; rend le pas de temps du vol. */
  tick(dt: number): number {
    if (!this.playing || this.finished) return 0;
    const before = this.time;
    this.time = Math.min(this.end, this.time + dt * this.speed);
    return this.time - before;
  }

  seek(time: number): void {
    this.time = Math.min(Math.max(time, this.start), this.end);
    this.jumped = true;
  }

  seekProgress(fraction: number): void {
    this.seek(this.start + fraction * (this.end - this.start));
  }

  toggle(): void {
    if (this.finished) this.seek(this.start);
    this.playing = !this.playing;
  }
}
