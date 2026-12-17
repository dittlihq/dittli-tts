/**
 * Kitten TTS 2 model helpers: metadata validation, tokens, per-run
 * post-processing, run joining. The model itself runs in ./engine.js.
 *
 * Mirrors kittenml 0.9.9 `kittentts2_tiny/model.py` (`_tokens`, `_chunk`,
 * `generate`): tokens are `[0] + ids + [end] + [0]`, the style vector is
 * the voice pack row for the token count, the end token's frames are cut,
 * 5 ms fades, and runs are joined with `gap_seconds` of silence.
 */

const FADE_SAMPLES = 120;

export function validateKittenMetadata(meta, source) {
  if (meta.architecture !== "kitten2") {
    throw new Error(`Unsupported model architecture "${meta.architecture}": ${source}`);
  }
  for (const k of [
    "language",
    "sample_rate",
    "vocab",
    "end_token",
    "style_dim",
    "style_rows",
    "voices",
  ]) {
    if (meta[k] === undefined) {
      throw new Error(`metadata sidecar missing field "${k}": ${source}`);
    }
  }
  if (!Array.isArray(meta.voices) || meta.voices.length === 0) {
    throw new Error(`metadata sidecar has no voices: ${source}`);
  }
  return meta;
}

/** IEEE 754 half -> float32 for a little-endian Uint16Array. */
export function float16ToFloat32(halves) {
  const out = new Float32Array(halves.length);
  for (let i = 0; i < halves.length; i++) {
    const h = halves[i];
    const sign = h & 0x8000 ? -1 : 1;
    const exp = (h >> 10) & 0x1f;
    const frac = h & 0x3ff;
    if (exp === 0) out[i] = sign * 2 ** -14 * (frac / 1024);
    else if (exp === 31) out[i] = frac ? Number.NaN : sign * Number.POSITIVE_INFINITY;
    else out[i] = sign * 2 ** (exp - 15) * (1 + frac / 1024);
  }
  return out;
}

export function phonemesToTokens(phonemes, vocab, endToken) {
  const ids = [0];
  for (const ch of phonemes) {
    const id = vocab[ch];
    if (id !== undefined) ids.push(id);
    else if (ch === "(" || ch === ")") ids.push(vocab[","]);
  }
  ids.push(endToken, 0);
  return ids;
}

/**
 * Trim and fade one run's waveform in place of kittenml's `_chunk`
 * post-processing. Returns a new Float32Array.
 */
export function postprocessRun(wave, durations, keepStart) {
  let total = 0;
  for (const d of durations) total += Number(d);
  const spf = Math.max(1, Math.round(wave.length / Math.max(total, 1)));
  const first = Number(durations[0]);
  const last = Number(durations[durations.length - 1]);
  const lead = keepStart ? 0 : Math.max(0, first - 1) * spf;
  const trail = Math.max(0, last - 1) * spf;
  let start = 0;
  let end = wave.length;
  if (lead + trail + spf < wave.length) {
    start = lead;
    end = wave.length - trail;
  }
  const w = new Float32Array(end - start);
  for (let i = 0; i < w.length; i++) {
    const s = wave[start + i];
    w[i] = s > 1 ? 1 : s < -1 ? -1 : s;
  }
  const f = Math.min(FADE_SAMPLES, Math.floor(w.length / 8));
  if (f > 0) {
    // np.linspace(0, 1, f): endpoints included.
    const step = f > 1 ? 1 / (f - 1) : 0;
    for (let i = 0; i < f; i++) {
      w[i] *= i * step;
      w[w.length - f + i] *= 1 - i * step;
    }
  }
  return w;
}

/** Joins the runs of a stream into one buffer, gaps included. */
export async function concatRuns(runs, sampleRate) {
  const parts = [];
  let length = 0;
  for await (const r of runs) {
    parts.push(r);
    length += r.gap + r.samples.length;
  }
  const samples = new Float32Array(length);
  let offset = 0;
  for (const r of parts) {
    offset += r.gap;
    samples.set(r.samples, offset);
    offset += r.samples.length;
  }
  return { samples, sampleRate: parts[0]?.sampleRate ?? sampleRate };
}
