/**
 * High-level DittliTTS tests with a mocked engine, mocked fetch, and the
 * stub Web Audio API from setup.js.
 */

import { afterEach, describe, expect, it, vi } from "vitest";

const engineRuns = [];

vi.mock("../../packages/tts-core/src/pico.js", () => {
  class FakeEngine {
    static async create() {
      return new FakeEngine();
    }
    info = { build: "kitten.wasm", threads: 1, relaxed: false, isolated: false };
    async synthesize(tokens) {
      engineRuns.push(tokens.length);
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

function makeMeta(language = "xx") {
  return {
    architecture: "kitten2",
    language,
    sample_rate: 24000,
    vocab: { a: 43, b: 44 },
    end_token: 10,
    style_dim: 2,
    style_rows: 4,
    voices: [{ key: "v", name: "V", file: `${language}/voices/v.bin`, dtype: "float32" }],
  };
}

function installFetch(routes) {
  globalThis.fetch = vi.fn(async (url, opts) => {
    const key = String(url);
    if (!(key in routes)) throw new Error(`unexpected fetch: ${key}`);
    if (opts?.signal?.aborted) {
      const err = new Error("aborted");
      err.name = "AbortError";
      throw err;
    }
    const entry = routes[key];
    if (typeof entry === "function") return entry();
    return entry;
  });
}

function jsonResp(obj) {
  return {
    ok: true,
    status: 200,
    json: async () => obj,
    arrayBuffer: async () => new Uint8Array([1, 2, 3]).buffer,
  };
}

function bytesResp(buf) {
  return { ok: true, status: 200, json: async () => ({}), arrayBuffer: async () => buf };
}

async function freshCore() {
  // Re-import on a fresh module graph so each test starts with an empty
  // language registry (registerLanguagePack mutates module state).
  vi.resetModules();
  const core = await import("../../packages/tts-core/src/index.js");
  const internal = await import("../../packages/tts-core/src/internal.js");
  internal._LANG_REGISTRY.clear();
  return { core, internal };
}

function makeRoutes(lang = "xx") {
  return {
    [`/tts/${lang}/metadata.json`]: jsonResp(makeMeta(lang)),
    [`/tts/${lang}/model.weights`]: bytesResp(new Uint8Array([1, 2, 3]).buffer),
    [`/tts/${lang}/voices/v.bin`]: bytesResp(new Float32Array(8).buffer),
  };
}

afterEach(() => {
  vi.restoreAllMocks();
});

describe("DittliTTS constructor", () => {
  it("requires language", async () => {
    const { core } = await freshCore();
    expect(() => new core.DittliTTS({ assetBase: "/tts/" })).toThrow(/language/);
  });

  it("requires assetBase", async () => {
    const { core } = await freshCore();
    expect(() => new core.DittliTTS({ language: "en" })).toThrow(/assetBase/);
  });

  it("registers explicit packs from opts.packs", async () => {
    const { core, internal } = await freshCore();
    const pack = {
      language: "xx",
      g2p: () => ({ chunks: [] }),
      assets: { metadata: "xx/m", model: "xx/o" },
    };
    new core.DittliTTS({ language: "xx", assetBase: "/tts/", packs: [pack] });
    expect(internal._LANG_REGISTRY.has("xx")).toBe(true);
  });

  it("normalizes the language tag", async () => {
    const { core } = await freshCore();
    const tts = new core.DittliTTS({ language: "de-DE", assetBase: "/tts/" });
    expect(tts._primaryLanguage).toBe("de");
  });
});

describe("DittliTTS.init", () => {
  it("loads the primary language and runs a warmup synth", async () => {
    const { core, internal } = await freshCore();
    localStorage.clear();
    engineRuns.length = 0;
    const pack = {
      language: "xx",
      g2p: Object.assign(
        vi.fn(() => ({ chunks: ["a"] })),
        { prepare: vi.fn(async () => {}) },
      ),
      assets: { metadata: "xx/metadata.json", model: "xx/model.weights" },
    };
    internal.registerLanguagePack(pack);
    installFetch(makeRoutes());

    const tts = new core.DittliTTS({ language: "xx", assetBase: "/tts/" });
    await tts.init();

    expect(pack.g2p.prepare).toHaveBeenCalledTimes(1);
    // No cached tile: the warmup tunes the engine instead of synthesising.
    expect(localStorage.getItem("dittli-tts:pico-tile:kitten.wasm")).toBe("2");
  });

  it("skips warmup when skipWarmup is true", async () => {
    const { core, internal } = await freshCore();
    const g2p = vi.fn(() => ({ chunks: ["a"] }));
    localStorage.clear();
    internal.registerLanguagePack({
      language: "xx",
      g2p,
      assets: { metadata: "xx/metadata.json", model: "xx/model.weights" },
    });
    installFetch(makeRoutes());

    const tts = new core.DittliTTS({
      language: "xx",
      assetBase: "/tts/",
      skipWarmup: true,
    });
    await tts.init();
    expect(g2p).not.toHaveBeenCalled();
    expect(localStorage.getItem("dittli-tts:pico-tile:kitten.wasm")).toBeNull();
  });

  it("is idempotent on success", async () => {
    const { core, internal } = await freshCore();
    internal.registerLanguagePack({
      language: "xx",
      g2p: () => ({ chunks: ["a"] }),
      assets: { metadata: "xx/metadata.json", model: "xx/model.weights" },
    });
    installFetch(makeRoutes());
    const tts = new core.DittliTTS({ language: "xx", assetBase: "/tts/", skipWarmup: true });
    await tts.init();
    const fetchCount = globalThis.fetch.mock.calls.length;
    await tts.init();
    await tts.init();
    expect(globalThis.fetch.mock.calls.length).toBe(fetchCount);
  });

  it("allows retry after a failed init", async () => {
    const { core, internal } = await freshCore();
    internal.registerLanguagePack({
      language: "xx",
      g2p: () => ({ chunks: ["a"] }),
      assets: { metadata: "xx/metadata.json", model: "xx/model.weights" },
    });

    let failOnce = true;
    globalThis.fetch = vi.fn(async (url) => {
      if (failOnce) {
        failOnce = false;
        throw new Error("network down");
      }
      const routes = makeRoutes();
      return routes[String(url)] ?? Promise.reject(new Error("no route"));
    });

    const tts = new core.DittliTTS({ language: "xx", assetBase: "/tts/", skipWarmup: true });
    await expect(tts.init()).rejects.toThrow(/network down/);
    // Retry should now succeed.
    await tts.init();
  });
});

describe("DittliTTS.loadLanguage", () => {
  it("dedups concurrent calls for the same language", async () => {
    const { core, internal } = await freshCore();
    internal.registerLanguagePack({
      language: "xx",
      g2p: () => ({ chunks: [] }),
      assets: { metadata: "xx/metadata.json", model: "xx/model.weights" },
    });
    installFetch(makeRoutes());
    const tts = new core.DittliTTS({ language: "xx", assetBase: "/tts/", skipWarmup: true });

    await Promise.all([tts.loadLanguage("xx"), tts.loadLanguage("xx"), tts.loadLanguage("xx")]);
    // metadata + model + default voice; concurrent calls share the in-flight promise.
    expect(globalThis.fetch.mock.calls.length).toBe(3);
  });

  it("loads a second language onto the same instance", async () => {
    const { core, internal } = await freshCore();
    const xxPack = {
      language: "xx",
      g2p: () => ({ chunks: [] }),
      assets: { metadata: "xx/metadata.json", model: "xx/model.weights" },
    };
    const yyPack = {
      language: "yy",
      g2p: () => ({ chunks: [] }),
      assets: { metadata: "yy/metadata.json", model: "yy/model.weights" },
    };
    internal.registerLanguagePack(xxPack);
    internal.registerLanguagePack(yyPack);

    installFetch({ ...makeRoutes("xx"), ...makeRoutes("yy") });

    const tts = new core.DittliTTS({ language: "xx", assetBase: "/tts/", skipWarmup: true });
    await tts.init();
    await tts.loadLanguage("yy");

    expect(tts._engines.has("xx")).toBe(true);
    expect(tts._engines.has("yy")).toBe(true);
  });

  it("throws when no pack is registered for the language", async () => {
    const { core } = await freshCore();
    installFetch({});
    const tts = new core.DittliTTS({ language: "xx", assetBase: "/tts/", skipWarmup: true });
    await expect(tts.init()).rejects.toThrow(/No language pack registered/);
  });
});

describe("DittliTTS.synthesize + play", () => {
  async function makeReady(language = "xx") {
    const { core, internal } = await freshCore();
    internal.registerLanguagePack({
      language,
      g2p: () => ({ chunks: ["ab"] }),
      assets: { metadata: `${language}/metadata.json`, model: `${language}/model.weights` },
    });
    installFetch(makeRoutes(language));
    const tts = new core.DittliTTS({
      language,
      assetBase: "/tts/",
      skipWarmup: true,
    });
    await tts.init();
    return { core, tts };
  }

  it("returns decoded float samples + sample rate", async () => {
    const { tts } = await makeReady();
    const out = await tts.synthesize("hello");
    expect(out.samples).toBeInstanceOf(Float32Array);
    expect(out.sampleRate).toBe(24000);
  });

  it("plays through to completion", async () => {
    const { tts } = await makeReady();
    await tts.play("hello");
    // resolved means onended fired through the AudioContext stub
  });

  it("aborts the previous play when called again", async () => {
    const { tts } = await makeReady();
    // First play: don't await, so the second call interrupts.
    const first = tts.play("one");
    const second = tts.play("two");
    await expect(first).rejects.toMatchObject({ name: "AbortError" });
    await second;
  });

  it("stop() aborts the current play", async () => {
    const { tts } = await makeReady();
    const promise = tts.play("hello");
    tts.stop();
    await expect(promise).rejects.toMatchObject({ name: "AbortError" });
  });
});

describe("DittliTTS.dispose", () => {
  it("stops the engine and prevents further use", async () => {
    const { core, internal } = await freshCore();
    internal.registerLanguagePack({
      language: "xx",
      g2p: () => ({ chunks: [] }),
      assets: { metadata: "xx/metadata.json", model: "xx/model.weights" },
    });
    installFetch(makeRoutes());
    const tts = new core.DittliTTS({ language: "xx", assetBase: "/tts/", skipWarmup: true });
    await tts.init();
    const runner = tts._engines.get("xx")._kitten.runner;
    await tts.dispose();
    expect(runner.terminated).toBe(true);
    expect(tts._disposed).toBe(true);
    expect(tts._engines.size).toBe(0);
    await expect(tts.synthesize("a")).rejects.toThrow(/disposed/);
    await expect(tts.loadLanguage("xx")).rejects.toThrow(/disposed/);
    await expect(tts.play("a")).rejects.toThrow(/disposed/);
  });
});

describe("DittliTTS.preloadWhenIdle", () => {
  it("returns an inited instance", async () => {
    const { core, internal } = await freshCore();
    internal.registerLanguagePack({
      language: "xx",
      g2p: () => ({ chunks: [] }),
      assets: { metadata: "xx/metadata.json", model: "xx/model.weights" },
    });
    installFetch(makeRoutes());
    const tts = await core.DittliTTS.preloadWhenIdle({
      language: "xx",
      assetBase: "/tts/",
      skipWarmup: true,
    });
    expect(tts).toBeInstanceOf(core.DittliTTS);
    expect(tts._engines.has("xx")).toBe(true);
  });
});
