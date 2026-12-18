/**
 * Engine tests with a mocked WebAssembly engine: asset-fetch flow, metadata
 * validation, AbortSignal propagation, abort during a run, and dispose.
 */

import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { fake, installFetch, packAssets, packMeta, packRoutes, resetFake } from "./fake-engine.js";

vi.mock("../../packages/tts-core/src/runner.js", () => import("./fake-engine.js"));

const routes = (meta = packMeta("xx")) => packRoutes("xx", meta, "/base/");

function fakePack(opts = {}) {
  return {
    language: "xx",
    g2p: Object.assign(
      vi.fn(() => ({ chunks: ["ab"] })),
      { prepare: opts.prepare },
    ),
    assets: packAssets("xx"),
  };
}

async function newEngine(pack = fakePack()) {
  const { Engine } = await import("../../packages/tts-core/src/engine.js");
  return new Engine({ pack, assetBase: "/base/", engineBase: "/base/engine/" });
}

beforeEach(resetFake);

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

    expect(globalThis.fetch.mock.calls.map((c) => String(c[0])).sort()).toEqual([
      "/base/xx/metadata.json",
      "/base/xx/model.weights",
      "/base/xx/voices/ann.bin",
    ]);
    expect(fake.created[0].base).toBe("/base/engine/");
    expect(prepare).toHaveBeenCalledWith(
      expect.objectContaining({ assetBase: "/base/", onProgress }),
    );
    expect(e.loaded).toBe(true);
    expect(e.runtime.build).toBe("dittli.wasm");
    expect(onProgress).toHaveBeenCalledWith(
      expect.objectContaining({ asset: "metadata", language: "xx" }),
    );
    expect(onProgress).toHaveBeenCalledWith(
      expect.objectContaining({ asset: "model", language: "xx" }),
    );
  });

  it("throws when metadata is missing required fields", async () => {
    installFetch(routes({ architecture: "dittli2", language: "xx" }));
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

  it("stops the engine when a later load step fails", async () => {
    const r = routes();
    r["/base/xx/voices/ann.bin"] = { ok: false, status: 404 };
    installFetch(r);
    const e = await newEngine();
    await expect(e.load()).rejects.toThrow(/404/);
    await new Promise((resolve) => setTimeout(resolve, 0));
    expect(fake.terminated).toBe(1);
    expect(e.loaded).toBe(false);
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
    expect(fake.runs[0].tokens).toEqual([0, 43, 44, 10, 0]);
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
    fake.stall = new Promise(() => {});
    const controller = new AbortController();
    const promise = e.synthesize("a", { signal: controller.signal });
    setTimeout(() => controller.abort("user cancelled"), 0);
    await expect(promise).rejects.toMatchObject({ name: "AbortError" });
  });

  it.each([0, -1, Number.NaN, Number.POSITIVE_INFINITY, 0.1, 10])(
    "rejects speed %s",
    async (speed) => {
      installFetch(routes());
      const e = await newEngine();
      await e.load();
      await expect(e.synthesize("a", { speed })).rejects.toThrow(RangeError);
      expect(fake.runs).toHaveLength(0);
    },
  );

  it("does not fail a voice load shared with a caller that aborted", async () => {
    const r = routes();
    let release;
    const gate = new Promise((resolve) => {
      release = resolve;
    });
    const bob = r["/base/xx/voices/bob.bin"];
    r["/base/xx/voices/bob.bin"] = {
      ok: true,
      status: 200,
      arrayBuffer: () => gate.then(() => bob.arrayBuffer()),
    };
    installFetch(r);
    const e = await newEngine();
    await e.load();
    const first = new AbortController();
    const a = e.synthesize("a", { speaker: "bob", signal: first.signal });
    const b = e.synthesize("b", { speaker: "bob" });
    first.abort();
    release();
    await expect(a).rejects.toMatchObject({ name: "AbortError" });
    await expect(b).resolves.toMatchObject({ sampleRate: 24000 });
  });

  it("resolves a default voice whose key has capitals", async () => {
    const meta = packMeta("xx", {
      default_voice: "Ann",
      voices: [{ key: "Ann", file: "xx/voices/ann.bin", dtype: "float32" }],
    });
    installFetch(routes(meta));
    const e = await newEngine();
    await e.load();
    expect(e.resolveVoice(undefined).key).toBe("Ann");
  });

  it("uses the named voice", async () => {
    installFetch(routes());
    const e = await newEngine();
    await e.load();
    await e.synthesize("hello", { speaker: "bob" });
    expect(fake.runs.at(-1).style).toEqual([204, 204, 204, 204]);
  });
});

describe("Engine.dispose", () => {
  it("terminates the engine", async () => {
    installFetch(routes());
    const e = await newEngine();
    await e.load();
    await e.dispose();
    expect(fake.terminated).toBe(1);
    expect(e.loaded).toBe(false);
  });
});
