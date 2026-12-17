/**
 * Kitten TTS 2 (nano / pico) model adapter, running on the Pico engine
 * (Rust/WebAssembly, see crates/kitten-engine and ./pico.js).
 *
 * Per run the engine takes token ids, a 256-float style vector and the
 * speed, and returns the waveform and per-token frame durations.
 *
 * Mirrors kittenml 0.9.9 `kittentts2_tiny/model.py` (`_tokens`, `_chunk`,
 * `generate`): tokens are `[0] + ids + [end] + [0]`, the style vector is
 * the voice pack row for the token count, the end token's frames are cut,
 * 5 ms fades, and runs are joined with `gap_seconds` of silence.
 */

import { _abortError, _resolveAsset } from "./internal.js";

const FADE_SAMPLES = 120;

export function validateKittenMetadata(meta, source) {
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

export class KittenModel {
  constructor({ meta, pack, assetBase }) {
    this.meta = meta;
    this.runner = null; // KittenEngine, set by Engine.load
    this.pack = pack;
    this.assetBase = assetBase;
    this._voices = new Map();
    this._voiceLoads = new Map();
    this._byName = new Map();
    for (const v of meta.voices) {
      this._byName.set(v.key.toLowerCase(), v);
      if (v.name) this._byName.set(v.name.toLowerCase(), v);
    }
    this.defaultVoice = meta.default_voice || meta.voices[0].key;
  }

  get voices() {
    return this.meta.voices.map(({ key, name, description }) => ({ key, name, description }));
  }

  resolveVoice(speaker) {
    if (speaker === undefined || speaker === null) return this._byName.get(this.defaultVoice);
    const v = this._byName.get(String(speaker).toLowerCase());
    if (!v) {
      const names = this.meta.voices.map((x) => x.name || x.key).join(", ");
      throw new Error(`Unknown voice "${speaker}" for "${this.meta.language}". Voices: ${names}`);
    }
    return v;
  }

  async loadVoice(voice, signal) {
    if (this._voices.has(voice.key)) return this._voices.get(voice.key);
    if (!this._voiceLoads.has(voice.key)) {
      const p = this._fetchVoice(voice, signal).finally(() => this._voiceLoads.delete(voice.key));
      this._voiceLoads.set(voice.key, p);
    }
    return this._voiceLoads.get(voice.key);
  }

  async _fetchVoice(voice, signal) {
    const url = _resolveAsset(this.assetBase, voice.file);
    const res = await fetch(url, signal ? { signal } : undefined);
    if (!res.ok) throw new Error(`Fetch failed (${res.status}) for ${url}`);
    const buf = await res.arrayBuffer();
    const expected = this.meta.style_rows * this.meta.style_dim;
    let table;
    if (voice.dtype === "float16") table = float16ToFloat32(new Uint16Array(buf));
    else table = new Float32Array(buf);
    if (table.length !== expected) {
      throw new Error(`voice "${voice.key}" has ${table.length} values, expected ${expected}`);
    }
    this._voices.set(voice.key, table);
    return table;
  }

  async load({ signal } = {}) {
    await this.loadVoice(this.resolveVoice(undefined), signal);
  }

  _style(table, tokenCount) {
    const dim = this.meta.style_dim;
    const row = Math.min(tokenCount - 1, this.meta.style_rows - 1);
    return table.slice(row * dim, (row + 1) * dim);
  }

  /**
   * Synthesises run by run. Each run comes out as soon as it is ready, with `gap`: the samples of
   * silence that go before it, so a player that starts run i at the end of run i-1 plus `gap`
   * plays exactly what `synthesize` returns. `phonemes` lists every run's length up front, which
   * lets a player estimate how far ahead synthesis is.
   */
  async *stream(text, { speaker, speed = 1.0, signal } = {}) {
    const voice = this.resolveVoice(speaker);
    const table = await this.loadVoice(voice, signal);
    const { chunks } = this.pack.g2p(text, { vocab: this.meta.vocab });
    const rate = this.meta.sample_rate;
    const gap = Math.round((this.meta.gap_seconds ?? 0.15) * rate);
    const phonemes = chunks.map((c) => c.length);
    for (let i = 0; i < chunks.length; i++) {
      if (signal?.aborted) throw _abortError(signal);
      const ids = phonemesToTokens(chunks[i], this.meta.vocab, this.meta.end_token);
      // fresh excitation noise per run, as in the reference model
      const seed = (Math.random() * 0xfffffffe + 1) >>> 0;
      const t0 = performance.now();
      const out = await _abortable(
        this.runner.synthesize(ids, this._style(table, ids.length), { speed, seed }),
        signal,
      );
      yield {
        samples: postprocessRun(out.wav, out.durations, i === 0),
        sampleRate: rate,
        gap: i > 0 ? gap : 0,
        index: i,
        phonemes,
        ms: performance.now() - t0,
      };
    }
  }

  async synthesize(text, opts = {}) {
    return concatRuns(this.stream(text, opts), this.meta.sample_rate);
  }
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

/** The engine cannot stop a run midway; an abort rejects at once and the run's result is dropped. */
async function _abortable(promise, signal) {
  if (!signal) return promise;
  if (signal.aborted) throw _abortError(signal);
  let onAbort;
  const aborted = new Promise((_, reject) => {
    onAbort = () => reject(_abortError(signal));
    signal.addEventListener("abort", onAbort, { once: true });
  });
  try {
    return await Promise.race([promise, aborted]);
  } finally {
    signal.removeEventListener("abort", onAbort);
  }
}
