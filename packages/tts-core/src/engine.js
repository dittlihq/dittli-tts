/**
 * Per-language `Engine`: one language pack's metadata, voices and WebAssembly
 * engine runner (./runner.js), and run-by-run synthesis.
 *
 * Per run the engine takes token ids, a 256-float style vector and the
 * speed, and returns the waveform and per-token frame durations; see
 * ./model.js for the token recipe and post-processing.
 *
 * `DittliTTS` keeps a `Map<normalizedLang, Engine>` of loaded engines.
 */

import { _abortError, _fetchOk, _resolveAsset } from "./internal.js";
import {
  concatRuns,
  float16ToFloat32,
  phonemesToTokens,
  postprocessRun,
  validateMetadata,
} from "./model.js";
import { WasmEngine } from "./runner.js";

// language-neutral warm-up text (unknown symbols are skipped)
const PROBE_PHONEMES = "həlˈoʊ, ðɪs ɪz ɐ ʃˈɔɾt tˈɛst ʊf ðə spˈitʃ ˈɛnʤən.";
const TILE_KEY = "dittli-tts:tile:";
// durations are divided by speed; far outside this range a run's frame count explodes
const MIN_SPEED = 0.25;
const MAX_SPEED = 4;

export class Engine {
  constructor({ pack, assetBase, engineBase, threads }) {
    this.pack = pack;
    this.assetBase = assetBase;
    this.engineBase = engineBase;
    this.threads = threads;
    this.meta = null;
    this.runner = null;
    this._voices = new Map();
    this._voiceLoads = new Map();
    this._byName = new Map();
  }

  get loaded() {
    return this.runner !== null;
  }

  /** Engine build in use, e.g. "dittli-mt-relaxed.wasm", with threads and isolation. */
  get runtime() {
    return this.runner.info;
  }

  get voices() {
    return this.meta.voices.map(({ key, name, description }) => ({ key, name, description }));
  }

  /** Fetches metadata and weights together, then starts the engine, the default voice and the G2P. */
  async load({ signal, onProgress } = {}) {
    const language = this.pack.language;
    const metadataUrl = _resolveAsset(this.assetBase, this.pack.assets.metadata);
    const modelUrl = _resolveAsset(this.assetBase, this.pack.assets.model);

    const [meta, weights] = await Promise.all([
      _fetchOk(metadataUrl, signal)
        .then((r) => r.json())
        .then((raw) => {
          const m = validateMetadata(raw, metadataUrl);
          onProgress?.({ asset: "metadata", language, loaded: 1, total: 1 });
          return m;
        }),
      _fetchOk(modelUrl, signal)
        .then((r) => r.arrayBuffer())
        .then((buf) => {
          onProgress?.({ asset: "model", language, loaded: buf.byteLength, total: buf.byteLength });
          return buf;
        }),
    ]);
    this.meta = meta;
    for (const v of meta.voices) {
      this._byName.set(v.key.toLowerCase(), v);
      if (v.name) this._byName.set(v.name.toLowerCase(), v);
    }
    this.defaultVoice = meta.default_voice || meta.voices[0].key;

    const runner = WasmEngine.create({ base: this.engineBase, weights, threads: this.threads });
    try {
      await Promise.all([
        runner,
        this.loadVoice(this.resolveVoice(undefined), signal),
        this.pack.g2p.prepare?.({ assetBase: this.assetBase, signal, onProgress }),
      ]);
    } catch (e) {
      runner.then(
        (r) => r.terminate(),
        () => {},
      );
      throw e;
    }
    this.runner = await runner;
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

  /** Concurrent callers share one fetch; a caller's signal only stops that caller's wait. */
  async loadVoice(voice, signal) {
    if (this._voices.has(voice.key)) return this._voices.get(voice.key);
    if (!this._voiceLoads.has(voice.key)) {
      const p = this._fetchVoice(voice).finally(() => this._voiceLoads.delete(voice.key));
      this._voiceLoads.set(voice.key, p);
    }
    return _abortable(this._voiceLoads.get(voice.key), signal);
  }

  async _fetchVoice(voice) {
    const url = _resolveAsset(this.assetBase, voice.file);
    const buf = await (await _fetchOk(url)).arrayBuffer();
    const expected = this.meta.style_rows * this.meta.style_dim;
    const table =
      voice.dtype === "float16" ? float16ToFloat32(new Uint16Array(buf)) : new Float32Array(buf);
    if (table.length !== expected) {
      throw new Error(`voice "${voice.key}" has ${table.length} values, expected ${expected}`);
    }
    this._voices.set(voice.key, table);
    return table;
  }

  _style(table, tokenCount) {
    const dim = this.meta.style_dim;
    const row = Math.min(tokenCount - 1, this.meta.style_rows - 1);
    return table.slice(row * dim, (row + 1) * dim);
  }

  /**
   * Gets the kernels compiled and hot before the first real request: times the engine's
   * convolution tiles once per device and build (cached in localStorage where available).
   */
  async warmup() {
    const ids = phonemesToTokens(PROBE_PHONEMES, this.meta.vocab, this.meta.end_token);
    const style = this._style(await this.loadVoice(this.resolveVoice(undefined)), ids.length);
    const key = TILE_KEY + this.runner.info.build;
    let tile = null;
    try {
      tile = globalThis.localStorage?.getItem(key) ?? null;
    } catch {
      // storage blocked
    }
    if (tile !== null && Number.isInteger(+tile)) {
      await this.runner.setTile(+tile);
      await this.runner.synthesize(ids, style, { seed: 1 });
      return;
    }
    const { tile: best } = await this.runner.autotune(ids, style, { reps: 1 });
    try {
      globalThis.localStorage?.setItem(key, String(best));
    } catch {
      // storage blocked
    }
  }

  /**
   * Synthesises run by run. Each run comes out as soon as it is ready, with `gap`: the samples of
   * silence that go before it, so a player that starts run i at the end of run i-1 plus `gap`
   * plays exactly what `synthesize` returns. `phonemes` lists every run's length up front, which
   * lets a player estimate how far ahead synthesis is.
   */
  async *stream(text, { speaker, speed = 1.0, signal } = {}) {
    if (!this.loaded) throw new Error("Engine.stream called before load()");
    if (!(speed >= MIN_SPEED && speed <= MAX_SPEED)) {
      throw new RangeError(`speed must be between ${MIN_SPEED} and ${MAX_SPEED}, got ${speed}`);
    }
    const table = await this.loadVoice(this.resolveVoice(speaker), signal);
    const { vocab, end_token: endToken, sample_rate: rate } = this.meta;
    const { chunks } = this.pack.g2p(text, { vocab });
    const gap = Math.round((this.meta.gap_seconds ?? 0.15) * rate);
    const phonemes = chunks.map((c) => c.length);
    for (let i = 0; i < chunks.length; i++) {
      if (signal?.aborted) throw _abortError(signal);
      const ids = phonemesToTokens(chunks[i], vocab, endToken);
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
    if (!this.loaded) throw new Error("Engine.synthesize called before load()");
    return concatRuns(this.stream(text, opts), this.meta.sample_rate);
  }

  async dispose() {
    this.runner?.terminate();
    this.runner = null;
  }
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
