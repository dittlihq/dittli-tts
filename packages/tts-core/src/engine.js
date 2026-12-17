/**
 * Per-language `Engine` — owns the model runner + its metadata, the
 * resolved language pack, and the inference call. Kitten packs run on the
 * Pico engine (./pico.js); VITS packs on onnxruntime-web, which is only
 * imported when such a pack loads.
 *
 * `DittliTTS` keeps a `Map<normalizedLang, Engine>` and dispatches
 * `synthesize()` calls to the engine for the requested language.
 */

import { _resolveAsset } from "./internal.js";
import { KittenModel, phonemesToTokens, validateKittenMetadata } from "./kitten.js";
import { KittenEngine } from "./pico.js";

// language-neutral warm-up text (unknown symbols are skipped)
const PROBE_PHONEMES = "həlˈoʊ, ðɪs ɪz ɐ ʃˈɔɾt tˈɛst ʊf ðə spˈitʃ ˈɛnʤən.";
const TILE_KEY = "dittli-tts:pico-tile:";

function _validateMetadata(meta, source) {
  for (const k of ["language", "language_id", "tone_offset", "sample_rate", "symbols"]) {
    if (meta[k] === undefined) {
      throw new Error(`metadata sidecar missing field "${k}": ${source}`);
    }
  }
  return meta;
}

async function _fetchJson(url, signal) {
  const res = await fetch(url, signal ? { signal } : undefined);
  if (!res.ok) throw new Error(`Fetch failed (${res.status}) for ${url}`);
  return await res.json();
}

async function _fetchArrayBuffer(url, signal) {
  const res = await fetch(url, signal ? { signal } : undefined);
  if (!res.ok) throw new Error(`Fetch failed (${res.status}) for ${url}`);
  return await res.arrayBuffer();
}

function _phonemesToIds(phones, tones, meta) {
  const symbolSet = meta._symbolMap;
  const unkId = symbolSet.UNK;
  const phoneIds = phones.map((p) => (symbolSet[p] !== undefined ? symbolSet[p] : unkId));
  const toneIds = tones.map((t) => t + meta.tone_offset);
  const langIds = new Array(phoneIds.length).fill(meta.language_id);
  return [phoneIds, toneIds, langIds];
}

function _insertBlanks(arr) {
  const n = arr.length;
  const out = new Array(n * 2 + 1).fill(0);
  for (let i = 0; i < n; i++) out[1 + i * 2] = arr[i];
  return out;
}

export class Engine {
  constructor({ pack, assetBase, engineBase, threads, ort }) {
    this.pack = pack;
    this.assetBase = assetBase;
    this.engineBase = engineBase;
    this.threads = threads;
    this.ortOptions = ort || {};
    this.session = null; // VITS: ORT session
    this._ort = null;
    this.metadata = null;
    this._symbolSet = null;
    this._kitten = null;
  }

  get architecture() {
    return this.metadata?.architecture || "vits";
  }

  /** Voices of a multi-voice pack, or [] for single-voice VITS packs. */
  get voices() {
    return this._kitten ? this._kitten.voices : [];
  }

  async load({ signal, onProgress } = {}) {
    const metadataUrl = _resolveAsset(this.assetBase, this.pack.assets.metadata);
    const modelUrl = _resolveAsset(this.assetBase, this.pack.assets.model);

    const raw = await _fetchJson(metadataUrl, signal);
    const arch = raw.architecture || "vits";
    let meta;
    if (arch === "kitten2") {
      meta = validateKittenMetadata(raw, metadataUrl);
      this._kitten = new KittenModel({ meta, pack: this.pack, assetBase: this.assetBase });
    } else if (arch === "vits") {
      meta = _validateMetadata(raw, metadataUrl);
      const symMap = {};
      for (let i = 0; i < meta.symbols.length; i++) symMap[meta.symbols[i]] = i;
      meta._symbolMap = symMap;
      this._symbolSet = new Set(meta.symbols);
    } else {
      throw new Error(`Unsupported model architecture "${arch}": ${metadataUrl}`);
    }
    this.metadata = meta;
    if (onProgress) {
      onProgress({ asset: "metadata", language: this.pack.language, loaded: 1, total: 1 });
    }

    const modelBytes = new Uint8Array(await _fetchArrayBuffer(modelUrl, signal));
    if (onProgress) {
      onProgress({
        asset: "model",
        language: this.pack.language,
        loaded: modelBytes.byteLength,
        total: modelBytes.byteLength,
      });
    }

    if (this._kitten) {
      this._kitten.runner = await KittenEngine.create({
        base: this.engineBase,
        weights: modelBytes.buffer,
        threads: this.threads,
      });
      await this._kitten.load({ signal });
    } else {
      this._ort = await import("./ort.js");
      this._ort.configureOrt(this.ortOptions);
      this.session = await this._ort.createSession(modelBytes, {
        executionProviders: this.ortOptions.executionProviders,
      });
    }

    if (typeof this.pack.g2p.prepare === "function") {
      await this.pack.g2p.prepare({ assetBase: this.assetBase, signal, onProgress });
    }
  }

  textToPhonemeIds(text) {
    const { phones, tones } = this.pack.g2p(text, { symbolSet: this._symbolSet });
    const [phoneIds, toneIds, langIds] = _phonemesToIds(phones, tones, this.metadata);
    return {
      phoneIds: _insertBlanks(phoneIds),
      toneIds: _insertBlanks(toneIds),
      langIds: _insertBlanks(langIds),
    };
  }

  /** Run-by-run synthesis; see KittenModel.stream. VITS packs yield one run. */
  /**
   * Gets the kernels compiled and hot before the first real request. Kitten: times the engine's
   * convolution tiles once per device and build (cached in localStorage where available).
   */
  async warmup() {
    if (!this._kitten) {
      await this.synthesize("a");
      return;
    }
    const k = this._kitten;
    const ids = phonemesToTokens(PROBE_PHONEMES, this.metadata.vocab, this.metadata.end_token);
    const table = await k.loadVoice(k.resolveVoice(undefined));
    const style = k._style(table, ids.length);
    const key = TILE_KEY + k.runner.info.build;
    let tile = null;
    try {
      tile = globalThis.localStorage?.getItem(key) ?? null;
    } catch {
      // storage blocked
    }
    if (tile !== null && Number.isInteger(+tile)) {
      await k.runner.setTile(+tile);
      await k.runner.synthesize(ids, style, { seed: 1 });
      return;
    }
    const { tile: best } = await k.runner.autotune(ids, style, { reps: 1 });
    try {
      globalThis.localStorage?.setItem(key, String(best));
    } catch {
      // storage blocked
    }
  }

  get loaded() {
    return this._kitten ? this._kitten.runner !== null : this.session !== null;
  }

  /** Build the engine picked for this browser, e.g. "kitten-mt-relaxed.wasm" (Kitten packs). */
  get runtime() {
    return this._kitten?.runner?.info ?? null;
  }

  async *stream(text, opts = {}) {
    if (!this.loaded) {
      throw new Error("Engine.stream called before load()");
    }
    if (this._kitten) {
      yield* this._kitten.stream(text, opts);
      return;
    }
    const t0 = performance.now();
    const { samples, sampleRate } = await this.synthesize(text, opts);
    yield {
      samples,
      sampleRate,
      gap: 0,
      index: 0,
      phonemes: [text.length],
      ms: performance.now() - t0,
    };
  }

  async synthesize(text, { speaker, speed = 1.0, signal } = {}) {
    if (!this.loaded) {
      throw new Error("Engine.synthesize called before load()");
    }
    if (this._kitten) {
      return this._kitten.synthesize(text, { speaker, speed, signal });
    }
    const { tensor, runSession } = this._ort;
    const meta = this.metadata;
    const spk2id = meta.spk2id || {};
    let sidValue = 0;
    if (speaker && spk2id[speaker] !== undefined) {
      sidValue = spk2id[speaker];
    }

    const { phoneIds, toneIds, langIds } = this.textToPhonemeIds(text);
    const seqLen = phoneIds.length;

    const feeds = {
      x: tensor("int64", BigInt64Array.from(phoneIds.map((v) => BigInt(v))), [1, seqLen]),
      x_lengths: tensor("int64", [BigInt(seqLen)], [1]),
      sid: tensor("int64", [BigInt(sidValue)], [1]),
      tone: tensor("int64", BigInt64Array.from(toneIds.map((v) => BigInt(v))), [1, seqLen]),
      language: tensor("int64", BigInt64Array.from(langIds.map((v) => BigInt(v))), [1, seqLen]),
      bert: tensor("float32", new Float32Array(seqLen * 1024), [1, 1024, seqLen]),
      ja_bert: tensor("float32", new Float32Array(seqLen * 768), [1, 768, seqLen]),
      noise_scale: tensor("float32", [0.667], [1]),
      noise_scale_w: tensor("float32", [0.8], [1]),
      length_scale: tensor("float32", [1.0 / speed], [1]),
    };

    const results = await runSession(this.session, feeds, signal);
    return {
      samples: results.audio.data,
      sampleRate: meta.sample_rate,
    };
  }

  async dispose() {
    if (this._kitten?.runner) {
      this._kitten.runner.terminate();
      this._kitten.runner = null;
    }
    if (this.session) await this._ort.releaseSession(this.session);
    this.session = null;
  }
}
