/**
 * Engine tests with a mocked Pico engine: asset-fetch flow, metadata
 * validation, AbortSignal propagation, abort during a run, and dispose.
 */

import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

const engine = { created: [], runs: [], stall: null };

vi.mock("../../packages/tts-core/src/pico.js", () => {
  class FakeEngine {
    static async create(opts) {
      engine.created.push(opts);
      return new FakeEngine();
    }
    info = { build: "kitten.wasm", threads: 1, relaxed: false, isolated: false };
    async synthesize(tokens, style, opts) {
      engine.runs.push({ tokens: Array.from(tokens), style: Array.from(style), ...opts });
      if (engine.stall) await engine.stall;
      return {
        wav: new Float32Array(tokens.length * 100),
        durations: Uint32Array.from({ length: tokens.length }, () => 2),
        ms: 1,
      };
    }
    async autotune() {
      return { tile: 2, ms: [] };
    }
    async setTile() {}
    terminate() {
      this.terminated = true;
    }
  }
  return { KittenEngine: FakeEngine };
});

function makeMeta(overrides = {}) {
  return {
    architecture: "kitten2",
    language: "xx",
    sample_rate: 24000,
    vocab: { a: 43, b: 44 },
    end_token: 10,
    style_dim: 2,
    style_rows: 4,
    voices: [
      { key: "ann", name: "Ann", file: "xx/voices/ann.bin", dtype: "float32" },
      { key: "bob", name: "Bob", file: "xx/voices/bob.bin", dtype: "float32" },
    ],
    ...overrides,
  };
}

function ok(body) {
  return { ok: true, status: 200, json: async () => body, arrayBuffer: async () => body };
}

function routes(meta = makeMeta()) {
  return {
    "/base/xx/metadata.json": ok(meta),
    "/base/xx/model.weights": ok(new Uint8Array([1, 2, 3, 4]).buffer),
    "/base/xx/voices/ann.bin": ok(new Float32Array(8).fill(1).buffer),
    "/base/xx/voices/bob.bin": ok(new Float32Array(8).fill(2).buffer),
  };
}

function installFetch(table) {
  globalThis.fetch = vi.fn(async (url, opts) => {
    const key = String(url);
    if (!(key in table)) throw new Error(`unexpected fetch: ${key}`);
    if (opts?.signal?.aborted) {
      const err = new Error("aborted");
      err.name = "AbortError";
      throw err;
    }
    return table[key];
  });
}

function fakePack(opts = {}) {
  return {
    language: "xx",
    g2p: Object.assign(
      vi.fn(() => ({ chunks: ["ab"] })),
      { prepare: opts.prepare },
    ),
    assets: { metadata: "xx/metadata.json", model: "xx/model.weights" },
  };
}

async function newEngine(pack = fakePack()) {
  const { Engine } = await import("../../packages/tts-core/src/engine.js");
  return new Engine({ pack, assetBase: "/base/", engineBase: "/base/engine/" });
}

beforeEach(() => {
  engine.created.length = 0;
  engine.runs.length = 0;
  engine.stall = null;
});

afterEach(() => {
  vi.restoreAllMocks();
});

describe("Engine.load", () => {
  it("fetches metadata, model and default voice, then calls pack.g2p.prepare", async () => {
    const prepare = vi.fn(async () => {});
    installFetch(routes());
    const e = await newEngine(fakePack({ prepare }));
    const onProgress = vi.fn();
    await e.load({ onProgress });

    expect(globalThis.fetch.mock.calls.map((c) => String(c[0]))).toEqual([
      "/base/xx/metadata.json",
      "/base/xx/model.weights",
      "/base/xx/voices/ann.bin",
    ]);
    expect(engine.created[0].base).toBe("/base/engine/");
    expect(prepare).toHaveBeenCalledWith(
      expect.objectContaining({ assetBase: "/base/", onProgress }),
    );
    expect(e.loaded).toBe(true);
    expect(e.architecture).toBe("kitten2");
    expect(e.runtime.build).toBe("kitten.wasm");
    expect(onProgress).toHaveBeenCalledWith(
      expect.objectContaining({ asset: "metadata", language: "xx" }),
    );
    expect(onProgress).toHaveBeenCalledWith(
      expect.objectContaining({ asset: "model", language: "xx" }),
    );
  });

  it("throws when metadata is missing required fields", async () => {
    installFetch(routes({ architecture: "kitten2", language: "xx" }));
    const e = await newEngine();
    await expect(e.load()).rejects.toThrow(/metadata sidecar/);
  });

  it("rejects other architectures", async () => {
    installFetch(routes({ language: "xx", symbols: [] }));
    const e = await newEngine();
    await expect(e.load()).rejects.toThrow(/Unsupported model architecture/);
  });

  it("propagates AbortSignal to fetch", async () => {
    const seen = [];
    globalThis.fetch = vi.fn(async (_url, opts) => {
      seen.push(opts?.signal);
      throw new Error("stop");
    });
    const e = await newEngine();
    const controller = new AbortController();
    await e.load({ signal: controller.signal }).catch(() => {});
    expect(seen[0]).toBe(controller.signal);
  });

  it("surfaces a non-OK fetch as an error", async () => {
    globalThis.fetch = vi.fn(async () => ({ ok: false, status: 404 }));
    const e = await newEngine();
    await expect(e.load()).rejects.toThrow(/404/);
  });
});

describe("Engine.synthesize", () => {
  it("returns float samples + sample rate", async () => {
    installFetch(routes());
    const e = await newEngine();
    await e.load();
    const out = await e.synthesize("hello");
    expect(out.sampleRate).toBe(24000);
    expect(out.samples).toBeInstanceOf(Float32Array);
    expect(engine.runs[0].tokens).toEqual([0, 43, 44, 10, 0]);
  });

  it("throws before load()", async () => {
    const e = await newEngine();
    await expect(e.synthesize("a")).rejects.toThrow(/before load/);
  });

  it("rejects on an already-aborted signal", async () => {
    installFetch(routes());
    const e = await newEngine();
    await e.load();
    const controller = new AbortController();
    controller.abort();
    await expect(e.synthesize("a", { signal: controller.signal })).rejects.toMatchObject({
      name: "AbortError",
    });
  });

  it("rejects at once when aborted during a run", async () => {
    installFetch(routes());
    const e = await newEngine();
    await e.load();
    engine.stall = new Promise(() => {});
    const controller = new AbortController();
    const promise = e.synthesize("a", { signal: controller.signal });
    setTimeout(() => controller.abort("user cancelled"), 0);
    await expect(promise).rejects.toMatchObject({ name: "AbortError" });
  });

  it("uses the named voice", async () => {
    installFetch(routes());
    const e = await newEngine();
    await e.load();
    await e.synthesize("hello", { speaker: "bob" });
    expect(engine.runs.at(-1).style).toEqual([2, 2]);
  });
});

describe("Engine.dispose", () => {
  it("terminates the engine", async () => {
    installFetch(routes());
    const e = await newEngine();
    await e.load();
    const runner = e._kitten.runner;
    await e.dispose();
    expect(runner.terminated).toBe(true);
    expect(e.loaded).toBe(false);
  });
});
