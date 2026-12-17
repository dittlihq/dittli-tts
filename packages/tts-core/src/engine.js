/**
 * Per-language `Engine` — owns the model runner + its metadata, the
 * resolved language pack, and the inference call. Packs run on the Pico
 * engine (./pico.js).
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

export class Engine {
  constructor({ pack, assetBase, engineBase, threads }) {
    this.pack = pack;
    this.assetBase = assetBase;
    this.engineBase = engineBase;
    this.threads = threads;
    this.metadata = null;
    this._kitten = null;
  }

  get architecture() {
    return this.metadata?.architecture ?? null;
  }

  /** Voices of the loaded pack. */
  get voices() {
    return this._kitten ? this._kitten.voices : [];
  }

  async load({ signal, onProgress } = {}) {
    const metadataUrl = _resolveAsset(this.assetBase, this.pack.assets.metadata);
    const modelUrl = _resolveAsset(this.assetBase, this.pack.assets.model);

    const raw = await _fetchJson(metadataUrl, signal);
    if (raw.architecture !== "kitten2") {
      throw new Error(`Unsupported model architecture "${raw.architecture}": ${metadataUrl}`);
    }
    const meta = validateKittenMetadata(raw, metadataUrl);
    const kitten = new KittenModel({ meta, pack: this.pack, assetBase: this.assetBase });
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

    kitten.runner = await KittenEngine.create({
      base: this.engineBase,
      weights: modelBytes.buffer,
      threads: this.threads,
    });
    await kitten.load({ signal });
    this._kitten = kitten;

    if (typeof this.pack.g2p.prepare === "function") {
      await this.pack.g2p.prepare({ assetBase: this.assetBase, signal, onProgress });
    }
  }

  /**
   * Gets the kernels compiled and hot before the first real request. Kitten: times the engine's
   * convolution tiles once per device and build (cached in localStorage where available).
   */
  async warmup() {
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
    return this._kitten?.runner != null;
  }

  /** Build the engine picked for this browser, e.g. "kitten-mt-relaxed.wasm". */
  get runtime() {
    return this._kitten?.runner?.info ?? null;
  }

  /** Run-by-run synthesis; see KittenModel.stream. */
  async *stream(text, opts = {}) {
    if (!this.loaded) {
      throw new Error("Engine.stream called before load()");
    }
    yield* this._kitten.stream(text, opts);
  }

  async synthesize(text, { speaker, speed = 1.0, signal } = {}) {
    if (!this.loaded) {
      throw new Error("Engine.synthesize called before load()");
    }
    return this._kitten.synthesize(text, { speaker, speed, signal });
  }

  async dispose() {
    if (this._kitten?.runner) {
      this._kitten.runner.terminate();
      this._kitten.runner = null;
    }
  }
}
