/**
 * Shared fakes for tests that run tts-core without the WebAssembly engine.
 *
 *   vi.mock("../../packages/tts-core/src/pico.js", () => import("./fake-engine.js"));
 *
 * The recorder lives on globalThis so it survives `vi.resetModules()`.
 */

import { vi } from "vitest";

globalThis.__fakeEngine ??= { created: [], runs: [], terminated: 0, stall: null };
export const fake = globalThis.__fakeEngine;

export function resetFake() {
  fake.created.length = 0;
  fake.runs.length = 0;
  fake.terminated = 0;
  fake.stall = null;
}

export class KittenEngine {
  static async create(opts) {
    fake.created.push(opts);
    return new KittenEngine();
  }
  info = { build: "kitten.wasm", threads: 1, relaxed: false, isolated: false };
  async synthesize(tokens, style, opts) {
    fake.runs.push({ tokens: Array.from(tokens), style: Array.from(style), ...opts });
    if (fake.stall) await fake.stall;
    return {
      wav: new Float32Array(tokens.length * 100).fill(0.5),
      durations: Uint32Array.from({ length: tokens.length }, () => 2),
      ms: 1,
    };
  }
  async autotune() {
    return { tile: 2, ms: [] };
  }
  async setTile() {}
  terminate() {
    fake.terminated++;
  }
}

/** kitten2 metadata for language `lang` with voices Ann (default) and Bob. */
export function kittenMeta(lang = "xx", overrides = {}) {
  return {
    architecture: "kitten2",
    language: lang,
    sample_rate: 24000,
    vocab: { a: 43, b: 44, " ": 16, ",": 3 },
    end_token: 10,
    gap_seconds: 0.01,
    style_dim: 4,
    style_rows: 6,
    default_voice: "ann",
    voices: [
      { key: "ann", name: "Ann", file: `${lang}/voices/ann.bin`, dtype: "float32" },
      { key: "bob", name: "Bob", file: `${lang}/voices/bob.bin`, dtype: "float32" },
    ],
    ...overrides,
  };
}

/** A 200 response whose json() and arrayBuffer() both return `body`. */
export function ok(body) {
  return { ok: true, status: 200, json: async () => body, arrayBuffer: async () => body };
}

/** Voice table of `rows` x `dim`, row r filled with `fill + r`. */
export function voiceBytes(rows, dim, fill) {
  return new Float32Array(rows * dim).map((_, i) => fill + Math.floor(i / dim)).buffer;
}

/** Routes for one language under `/tts/`: metadata, weights, Ann (100 + row), Bob (200 + row). */
export function packRoutes(lang = "xx", meta = kittenMeta(lang), base = "/tts/") {
  return {
    [`${base}${lang}/metadata.json`]: ok(meta),
    [`${base}${lang}/model.weights`]: ok(new Uint8Array([1, 2, 3, 4]).buffer),
    [`${base}${lang}/voices/ann.bin`]: ok(voiceBytes(6, 4, 100)),
    [`${base}${lang}/voices/bob.bin`]: ok(voiceBytes(6, 4, 200)),
  };
}

export function packAssets(lang = "xx") {
  return { metadata: `${lang}/metadata.json`, model: `${lang}/model.weights` };
}

/** Mock fetch over a route table; honours an aborted signal like the DOM does. */
export function installFetch(routes) {
  globalThis.fetch = vi.fn(async (url, opts) => {
    const key = String(url);
    if (!(key in routes)) throw new Error(`unexpected fetch: ${key}`);
    if (opts?.signal?.aborted) {
      const err = new Error("aborted");
      err.name = "AbortError";
      throw err;
    }
    return routes[key];
  });
}

/** tts-core on a fresh module graph with an empty language registry. */
export async function freshCore() {
  vi.resetModules();
  const core = await import("../../packages/tts-core/src/index.js");
  const internal = await import("../../packages/tts-core/src/internal.js");
  internal._LANG_REGISTRY.clear();
  return { core, internal };
}
