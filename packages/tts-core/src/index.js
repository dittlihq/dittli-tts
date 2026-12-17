/**
 * DittliTTS — text-to-speech in the browser, computed locally by a
 * Rust/WebAssembly engine in a Web Worker.
 *
 *   import { DittliTTS } from "@dittli/tts-core";
 *   import "@dittli/tts-de";  // side-effect registers the German pack
 *
 *   const tts = new DittliTTS({ language: "de", assetBase: "/tts/" });
 *   await tts.play("Hallo Welt");
 *
 * The consumer copies `node_modules/@dittli/tts-{en,de}/assets` and
 * `tts-core/engine/` into one tree at `assetBase`. See README.
 */

import { createAudioContext, playStream } from "./audio.js";
import { Engine } from "./engine.js";
import {
  _defaultOrtAssetBase,
  _getLanguagePack,
  _normalizeLanguage,
  _resolveAsset,
  registerLanguagePack,
} from "./internal.js";
import { applyLexicon } from "./lexicon.js";

export { AudioContextLockedError, floatToWav } from "./audio.js";

export class DittliTTS {
  constructor(opts = {}) {
    if (!opts.language) {
      throw new Error("DittliTTS: { language } is required");
    }
    if (!opts.assetBase) {
      throw new Error("DittliTTS: { assetBase } is required");
    }

    this._primaryLanguage = _normalizeLanguage(opts.language);
    this._assetBase = opts.assetBase;
    this._engineBase = opts.engineBase || _resolveAsset(opts.assetBase, "engine/");
    this._threads = opts.threads;
    this._ortAssetBase = opts.ortAssetBase || _defaultOrtAssetBase(opts.assetBase);
    this._executionProviders = opts.executionProviders || ["wasm"];
    this._verbose = opts.verbose === true;
    this._onProgress = opts.onProgress || null;
    this._skipWarmup = opts.skipWarmup === true;
    this._extraPacks = opts.packs || [];
    this._lexicons = new Map();
    for (const [lang, entries] of Object.entries(opts.lexicon || {})) {
      this.setLexicon(lang, entries);
    }

    this._engines = new Map();
    this._inflight = new Map();
    this._audioContext = null;
    this._currentPlayController = null;
    this._initPromise = null;
    this._disposed = false;

    for (const pack of this._extraPacks) {
      registerLanguagePack(pack);
    }
  }

  /**
   * Idempotent. Loads the primary language and runs a kernel warmup.
   *
   * A successful init is sticky — subsequent calls return the cached
   * promise. A failed init (e.g., transient network error during asset
   * fetch) resets internal state so the next `init()` call retries.
   */
  async init() {
    if (this._initPromise) return this._initPromise;
    const promise = this._init();
    this._initPromise = promise;
    try {
      await promise;
    } catch (err) {
      if (this._initPromise === promise) this._initPromise = null;
      throw err;
    }
    return promise;
  }

  async _init() {
    await this.loadLanguage(this._primaryLanguage);
    if (!this._skipWarmup) {
      try {
        await this._engines.get(this._primaryLanguage).warmup();
      } catch (e) {
        // Warmup failures are non-fatal — the real synthesize() call
        // will surface the same error with the actual input.
        if (this._verbose) console.warn("DittliTTS warmup failed:", e);
      }
    }
  }

  /** Load a second (or third) language onto this instance. Idempotent. */
  async loadLanguage(language, { signal } = {}) {
    if (this._disposed) throw new Error("DittliTTS: instance has been disposed");
    const key = _normalizeLanguage(language);
    if (this._engines.has(key)) return;
    if (this._inflight.has(key)) {
      await this._inflight.get(key);
      return;
    }
    const promise = this._loadLanguage(key, signal);
    this._inflight.set(key, promise);
    try {
      const engine = await promise;
      this._engines.set(key, engine);
    } finally {
      this._inflight.delete(key);
    }
  }

  async _loadLanguage(key, signal) {
    const pack = _getLanguagePack(key);
    if (!pack) {
      throw new Error(
        `No language pack registered for "${key}". ` +
          `Import the matching package: import "@dittli/tts-${key}"`,
      );
    }
    const engine = new Engine({
      pack,
      assetBase: this._assetBase,
      engineBase: this._engineBase,
      threads: this._threads,
      ort: {
        wasmPaths: this._ortAssetBase,
        verbose: this._verbose,
        executionProviders: this._executionProviders,
      },
    });
    await engine.load({ signal, onProgress: this._onProgress });
    return engine;
  }

  /** Pure inference. Returns decoded float samples + sample rate. */
  async synthesize(text, opts = {}) {
    const { engine, text: t } = await this._prepare(text, opts);
    return engine.synthesize(t, { speaker: opts.speaker, speed: opts.speed, signal: opts.signal });
  }

  /**
   * Run-by-run inference: yields `{ samples, sampleRate, gap, index, phonemes, ms }` as each run
   * (at most one or a few sentences) is ready. `gap` is the silence, in samples, that goes before
   * the run; joining runs with their gaps gives exactly what `synthesize()` returns.
   */
  async *stream(text, opts = {}) {
    const { engine, text: t } = await this._prepare(text, opts);
    yield* engine.stream(t, { speaker: opts.speaker, speed: opts.speed, signal: opts.signal });
  }

  async _prepare(text, opts) {
    if (this._disposed) throw new Error("DittliTTS: instance has been disposed");
    const lang = _normalizeLanguage(opts.language || this._primaryLanguage);
    let engine = this._engines.get(lang);
    if (!engine) {
      await this.loadLanguage(lang, { signal: opts.signal });
      engine = this._engines.get(lang);
    }
    const base = this._lexicons.get(lang);
    return { engine, text: applyLexicon(text, opts.lexicon ? { ...base, ...opts.lexicon } : base) };
  }

  /**
   * Custom pronunciations for a language: `{ [word]: replacement }`, matched
   * as whole words, case-insensitive. Replaces the previous entries; pass
   * null to clear.
   */
  setLexicon(language, entries) {
    const lang = _normalizeLanguage(language);
    if (entries) this._lexicons.set(lang, { ...entries });
    else this._lexicons.delete(lang);
  }

  /**
   * Voices of a loaded language (multi-voice packs). Single-voice packs
   * return []. Throws if the language is not loaded yet.
   */
  voices(language) {
    const lang = _normalizeLanguage(language || this._primaryLanguage);
    const engine = this._engines.get(lang);
    if (!engine) throw new Error(`DittliTTS: language "${lang}" is not loaded`);
    return engine.voices;
  }

  /**
   * Synthesize and play through an instance-owned AudioContext. Playback starts as soon as the
   * first run is ready; later runs are scheduled sample-accurately behind it, so the audio is the
   * same as playing `synthesize()`'s output.
   */
  async play(text, opts = {}) {
    if (this._disposed) throw new Error("DittliTTS: instance has been disposed");

    this._currentPlayController?.abort();
    const internal = new AbortController();
    this._currentPlayController = internal;

    const userSignal = opts.signal;
    const onUserAbort = () => internal.abort(userSignal?.reason);
    if (userSignal) {
      if (userSignal.aborted) internal.abort(userSignal.reason);
      else userSignal.addEventListener("abort", onUserAbort, { once: true });
    }

    try {
      // created before the first await, while the user gesture still counts
      if (!this._audioContext) {
        this._audioContext = createAudioContext();
      }
      await playStream({
        runs: this.stream(text, { ...opts, signal: internal.signal }),
        audioContext: this._audioContext,
        signal: internal.signal,
      });
    } finally {
      if (userSignal) userSignal.removeEventListener("abort", onUserAbort);
      if (this._currentPlayController === internal) {
        this._currentPlayController = null;
      }
    }
  }

  /**
   * What runs a loaded language: for Kitten packs `{ build, threads, relaxed, isolated }`
   * (isolated: the page is cross-origin isolated, which threads need); null for VITS packs.
   */
  runtime(language) {
    const lang = _normalizeLanguage(language || this._primaryLanguage);
    const engine = this._engines.get(lang);
    if (!engine) throw new Error(`DittliTTS: language "${lang}" is not loaded`);
    const i = engine.runtime;
    return i
      ? { build: i.build, threads: i.threads, relaxed: i.relaxed, isolated: i.isolated }
      : null;
  }

  /** Stop any current playback without disposing the engine. */
  stop() {
    this._currentPlayController?.abort();
    this._currentPlayController = null;
  }

  /** Stop the engine workers (and any ORT sessions) and close the AudioContext. */
  async dispose() {
    this._disposed = true;
    this.stop();
    for (const engine of this._engines.values()) {
      await engine.dispose();
    }
    this._engines.clear();
    if (this._audioContext) {
      try {
        await this._audioContext.close();
      } catch {
        // already closed
      }
      this._audioContext = null;
    }
  }

  /**
   * Construct + init in one call, scheduled via requestIdleCallback
   * (falls back to setTimeout(0) on Safari). Returns the live instance.
   */
  static preloadWhenIdle(opts) {
    return new Promise((resolve, reject) => {
      const schedule =
        typeof globalThis.requestIdleCallback === "function"
          ? globalThis.requestIdleCallback
          : (cb) => setTimeout(cb, 0);
      schedule(async () => {
        try {
          const tts = new DittliTTS(opts);
          await tts.init();
          resolve(tts);
        } catch (e) {
          reject(e);
        }
      });
    });
  }
}

export default DittliTTS;
