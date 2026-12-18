/**
 * High-level DittliTTS tests with a mocked engine, mocked fetch, and the
 * stub Web Audio API from setup.js.
 */

import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { fake, freshCore, installFetch, packAssets, packRoutes, resetFake } from "./fake-engine.js";

vi.mock("../../packages/tts-core/src/runner.js", () => import("./fake-engine.js"));

const makeRoutes = (lang = "xx") => packRoutes(lang);

beforeEach(resetFake);

afterEach(() => {
  vi.restoreAllMocks();
});

describe("DittliTTS constructor", () => {
  it("requires language", async () => {
    const { core } = await freshCore();
    expect(() => new core.DittliTTS({ assetBase: "/tts/" })).toThrow(/language/);
  });

  it("defaults assetBase to /tts/", async () => {
    const { core } = await freshCore();
    const tts = new core.DittliTTS({ language: "en" });
    expect(tts._assetBase).toBe("/tts/");
    expect(tts._engineBase).toBe("/tts/engine/");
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
    const pack = {
      language: "xx",
      g2p: Object.assign(
        vi.fn(() => ({ chunks: ["a"] })),
        { prepare: vi.fn(async () => {}) },
      ),
      assets: packAssets("xx"),
    };
    internal.registerLanguagePack(pack);
    installFetch(makeRoutes());

    const tts = new core.DittliTTS({ language: "xx", assetBase: "/tts/" });
    await tts.init();

    expect(pack.g2p.prepare).toHaveBeenCalledTimes(1);
    // No cached tile: the warmup tunes the engine instead of synthesising.
    expect(localStorage.getItem("dittli-tts:tile:dittli.wasm")).toBe("2");
  });

  it("skips warmup when skipWarmup is true", async () => {
    const { core, internal } = await freshCore();
    const g2p = vi.fn(() => ({ chunks: ["a"] }));
    localStorage.clear();
    internal.registerLanguagePack({
      language: "xx",
      g2p,
      assets: packAssets("xx"),
    });
    installFetch(makeRoutes());

    const tts = new core.DittliTTS({
      language: "xx",
      assetBase: "/tts/",
      skipWarmup: true,
    });
    await tts.init();
    expect(g2p).not.toHaveBeenCalled();
    expect(localStorage.getItem("dittli-tts:tile:dittli.wasm")).toBeNull();
  });

  it("is idempotent on success", async () => {
    const { core, internal } = await freshCore();
    internal.registerLanguagePack({
      language: "xx",
      g2p: () => ({ chunks: ["a"] }),
      assets: packAssets("xx"),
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
      assets: packAssets("xx"),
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
      assets: packAssets("xx"),
    });
    installFetch(makeRoutes());
    const tts = new core.DittliTTS({ language: "xx", assetBase: "/tts/", skipWarmup: true });

    await Promise.all([tts.loadLanguage("xx"), tts.loadLanguage("xx"), tts.loadLanguage("xx")]);
    // metadata + model + default voice; concurrent calls share the in-flight promise.
    expect(globalThis.fetch.mock.calls.length).toBe(3);
  });

  it("does not fail a load shared with a caller that aborted", async () => {
    const { core, internal } = await freshCore();
    internal.registerLanguagePack({
      language: "xx",
      g2p: () => ({ chunks: [] }),
      assets: packAssets("xx"),
    });
    installFetch(makeRoutes());
    const tts = new core.DittliTTS({ language: "xx", skipWarmup: true });
    const ctl = new AbortController();
    const first = tts.loadLanguage("xx", { signal: ctl.signal });
    const second = tts.loadLanguage("xx");
    ctl.abort();
    await expect(first).rejects.toMatchObject({ name: "AbortError" });
    await expect(second).resolves.toBeUndefined();
    expect(fake.created).toHaveLength(1);
  });

  it("loads a second language onto the same instance", async () => {
    const { core, internal } = await freshCore();
    const xxPack = {
      language: "xx",
      g2p: () => ({ chunks: [] }),
      assets: packAssets("xx"),
    };
    const yyPack = {
      language: "yy",
      g2p: () => ({ chunks: [] }),
      assets: packAssets("yy"),
    };
    internal.registerLanguagePack(xxPack);
    internal.registerLanguagePack(yyPack);

    installFetch({ ...makeRoutes("xx"), ...makeRoutes("yy") });

    const tts = new core.DittliTTS({ language: "xx", assetBase: "/tts/", skipWarmup: true });
    await tts.init();
    await tts.loadLanguage("yy");

    expect(tts.runtime("xx").build).toBe("dittli.wasm");
    expect(tts.runtime("yy").build).toBe("dittli.wasm");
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
      assets: packAssets(language),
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
      assets: packAssets("xx"),
    });
    installFetch(makeRoutes());
    const tts = new core.DittliTTS({ language: "xx", assetBase: "/tts/", skipWarmup: true });
    await tts.init();
    await tts.dispose();
    expect(fake.terminated).toBe(1);
    await expect(tts.synthesize("a")).rejects.toThrow(/disposed/);
    await expect(tts.loadLanguage("xx")).rejects.toThrow(/disposed/);
    await expect(tts.play("a")).rejects.toThrow(/disposed/);
  });

  it("does not keep an engine whose load finishes after dispose", async () => {
    const { core, internal } = await freshCore();
    internal.registerLanguagePack({
      language: "xx",
      g2p: () => ({ chunks: [] }),
      assets: packAssets("xx"),
    });
    const routes = makeRoutes();
    let release;
    const voice = routes["/tts/xx/voices/ann.bin"];
    routes["/tts/xx/voices/ann.bin"] = new Promise((r) => (release = () => r(voice)));
    installFetch(routes);
    const tts = new core.DittliTTS({ language: "xx", skipWarmup: true });
    const init = tts.init();
    await vi.waitFor(() => expect(fake.created).toHaveLength(1));
    await tts.dispose();
    release();
    await expect(init).rejects.toThrow();
    expect(tts._engines.size).toBe(0);
    expect(fake.terminated).toBe(1);
  });
});

describe("DittliTTS.preloadWhenIdle", () => {
  it("returns an inited instance", async () => {
    const { core, internal } = await freshCore();
    internal.registerLanguagePack({
      language: "xx",
      g2p: () => ({ chunks: [] }),
      assets: packAssets("xx"),
    });
    installFetch(makeRoutes());
    const tts = await core.DittliTTS.preloadWhenIdle({
      language: "xx",
      assetBase: "/tts/",
      skipWarmup: true,
    });
    expect(tts).toBeInstanceOf(core.DittliTTS);
    expect(tts.runtime().build).toBe("dittli.wasm");
  });
});
