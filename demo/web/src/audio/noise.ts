/**
 * Les matières premières du son, calculées une fois au démarrage : quelques secondes de bruit jouées en boucle
 * (durées différentes pour que les boucles ne se recalent jamais ensemble).
 *
 * - brun : intégrale du blanc, énergie dans le grave (grondement du moteur, houle) ;
 * - rose : énergie égale par octave (rugissement, vent) ; méthode de Paul Kellet ;
 * - blanc : sifflements (RCS, embruns) ;
 * - crépitement : la signature à l'oreille d'un moteur-fusée. Le jet supersonique émet des ondes de choc en « N »
 *   (surpression brève puis dépression) qui arrivent comme une pluie d'impulsions irrégulières, la plupart faibles,
 *   quelques-unes très fortes. On les tire au hasard (processus de Poisson, amplitudes à queue lourde).
 */

function buffer(ctx: BaseAudioContext, seconds: number, fill: (data: Float32Array, rate: number) => void): AudioBuffer {
  const out = ctx.createBuffer(1, Math.round(seconds * ctx.sampleRate), ctx.sampleRate);
  const data = out.getChannelData(0);
  fill(data, ctx.sampleRate);
  let peak = 0;
  for (const v of data) peak = Math.max(peak, Math.abs(v));
  if (peak > 0) for (let i = 0; i < data.length; i++) data[i] /= peak;
  return out;
}

export function whiteNoise(ctx: BaseAudioContext, seconds: number): AudioBuffer {
  return buffer(ctx, seconds, (d) => {
    for (let i = 0; i < d.length; i++) d[i] = Math.random() * 2 - 1;
  });
}

export function pinkNoise(ctx: BaseAudioContext, seconds: number): AudioBuffer {
  return buffer(ctx, seconds, (d) => {
    let b0 = 0, b1 = 0, b2 = 0, b3 = 0, b4 = 0, b5 = 0, b6 = 0;
    for (let i = 0; i < d.length; i++) {
      const w = Math.random() * 2 - 1;
      b0 = 0.99886 * b0 + w * 0.0555179;
      b1 = 0.99332 * b1 + w * 0.0750759;
      b2 = 0.969 * b2 + w * 0.153852;
      b3 = 0.8665 * b3 + w * 0.3104856;
      b4 = 0.55 * b4 + w * 0.5329522;
      b5 = -0.7616 * b5 - w * 0.016898;
      d[i] = b0 + b1 + b2 + b3 + b4 + b5 + b6 + w * 0.5362;
      b6 = w * 0.115926;
    }
  });
}

export function brownNoise(ctx: BaseAudioContext, seconds: number): AudioBuffer {
  return buffer(ctx, seconds, (d) => {
    let last = 0;
    for (let i = 0; i < d.length; i++) {
      last = (last + 0.02 * (Math.random() * 2 - 1)) / 1.02; // intégrale « qui fuit » : pas de dérive
      d[i] = last;
    }
  });
}

/**
 * Pluie d'ondes en N, par rafales : la densité varie lentement (de 150 à 1 400 impulsions par seconde), la plupart
 * des chocs sont moyens (0,2 à 1,2 ms), et 3 % sont de gros « pops » plus longs (2 à 6 ms) qui donnent le grain
 * déchiré. Normalisé sur la moyenne quadratique plutôt que sur le pic : le crépitement garde du corps.
 */
export function crackleNoise(ctx: BaseAudioContext, seconds: number): AudioBuffer {
  const out = ctx.createBuffer(1, Math.round(seconds * ctx.sampleRate), ctx.sampleRate);
  const d = out.getChannelData(0);
  const sr = ctx.sampleRate;
  let density = 0.5; // 0 … 1, marche aléatoire lissée
  for (let i = 0; i < d.length; i++) {
    if (i % 64 === 0) density = Math.min(1, Math.max(0, density + (Math.random() - 0.5) * 0.08));
    const rate = 150 + 1250 * density * density;
    if (Math.random() >= rate / sr) continue;
    const pop = Math.random() < 0.03;
    const amp = (pop ? 0.9 + 0.6 * Math.random() : 0.15 + 0.6 * Math.random() ** 2) * (Math.random() < 0.5 ? -1 : 1);
    const n = Math.max(3, Math.round((pop ? 0.002 + 0.004 * Math.random() : 0.0002 + 0.001 * Math.random()) * sr));
    for (let k = 0; k < n && i + k < d.length; k++) d[i + k] += amp * (1 - (2 * k) / n); // le « N »
  }
  let sum = 0;
  for (const v of d) sum += v * v;
  const rms = Math.sqrt(sum / d.length) || 1;
  for (let i = 0; i < d.length; i++) d[i] = Math.max(-1, Math.min(1, (d[i] / rms) * 0.25));
  return out;
}

/** Battement du jet : bruit très grave (< 40 Hz), centré sur 0, pour faire trembler l'amplitude du moteur. */
export function flutterNoise(ctx: BaseAudioContext, seconds: number): AudioBuffer {
  return buffer(ctx, seconds, (d, sr) => {
    let y = 0;
    let z = 0;
    const a = Math.exp((-2 * Math.PI * 35) / sr); // deux pôles à 35 Hz
    for (let i = 0; i < d.length; i++) {
      y = a * y + (1 - a) * (Math.random() * 2 - 1);
      z = a * z + (1 - a) * y;
      d[i] = z;
    }
  });
}
