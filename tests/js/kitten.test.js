/**
 * Kitten TTS 2 adapter: token recipe, post-processing parity with
 * kittenml's numpy code (fixture generated from kittenml 0.9.9
 * `_chunk`), fp16 voice decoding, and DittliTTS dispatch with a mocked engine.
 */

import { afterEach, describe, expect, it, vi } from "vitest";
import {
  float16ToFloat32,
  phonemesToTokens,
  postprocessRun,
} from "../../packages/tts-core/src/kitten.js";
import cases from "./fixtures/kitten_postprocess.json" with { type: "json" };

const runCalls = [];
const engineOpts = [];

vi.mock("../../packages/tts-core/src/pico.js", () => {
  class FakeEngine {
    static async create(opts) {
      engineOpts.push(opts);
      return new FakeEngine();
    }
    info = { build: "kitten.wasm", threads: 1, relaxed: false, isolated: false };
    async synthesize(tokens, style, opts) {
      runCalls.push({ tokens: Array.from(tokens), style: Array.from(style), ...opts });
      const t = tokens.length;
      return {
        wav: new Float32Array(t * 100).fill(0.5),
        durations: Uint32Array.from({ length: t }, () => 2),
        ms: 1,
      };
    }
    async autotune() {
      return { tile: 2, ms: [] };
    }
    async setTile() {}
    terminate() {}
  }
  return { KittenEngine: FakeEngine };
});

describe("phonemesToTokens", () => {
  const vocab = { a: 43, b: 44, ",": 3, " ": 16 };

  it("wraps ids in [0] ... [end, 0] and drops unknown symbols", () => {
    expect(phonemesToTokens("a b", vocab, 10)).toEqual([0, 43, 16, 44, 10, 0]);
    expect(phonemesToTokens("a☃b", vocab, 10)).toEqual([0, 43, 44, 10, 0]);
  });

  it("maps parentheses to a comma", () => {
    expect(phonemesToTokens("(a)", vocab, 10)).toEqual([0, 3, 43, 3, 10, 0]);
  });
});

describe("postprocessRun", () => {
  it.each(cases.map((c, i) => [i, c]))("matches kittenml _chunk (case %i)", (_i, c) => {
    const out = postprocessRun(
      Float32Array.from(c.wave),
      c.dur.map((d) => BigInt(d)),
      c.keep,
    );
    expect(out.length).toBe(c.out.length);
    let maxErr = 0;
    for (let i = 0; i < out.length; i++) maxErr = Math.max(maxErr, Math.abs(out[i] - c.out[i]));
    expect(maxErr).toBeLessThan(1e-6);
  });
});

describe("float16ToFloat32", () => {
  it("decodes normals, subnormals, infinities", () => {
    const bits = [0, 15360, 49152, 14336, 31743, 32936, 1, 31744, 13652];
    const want = [0, 1, -2, 0.5, 65504, -1.0013580322265625e-5, 2 ** -24, Infinity, 0.3330078125];
    expect(Array.from(float16ToFloat32(Uint16Array.from(bits)))).toEqual(want);
  });
});

function voiceBytes(rows, dim, fill) {
  return new Float32Array(rows * dim).map((_, i) => fill + Math.floor(i / dim)).buffer;
}

function kittenMeta() {
  return {
    architecture: "kitten2",
    language: "kx",
    sample_rate: 24000,
    vocab: { a: 43, b: 44, " ": 16, ",": 3 },
    end_token: 10,
    gap_seconds: 0.01,
    style_dim: 4,
    style_rows: 6,
    default_voice: "ann",
    voices: [
      { key: "ann", name: "Ann", file: "kx/voices/ann.bin", dtype: "float32" },
      { key: "bob", name: "Bob", file: "kx/voices/bob.bin", dtype: "float32" },
    ],
  };
}

async function readyKitten(g2p) {
  vi.resetModules();
  runCalls.length = 0;
  const core = await import("../../packages/tts-core/src/index.js");
  const internal = await import("../../packages/tts-core/src/internal.js");
  internal._LANG_REGISTRY.clear();
  internal.registerLanguagePack({
    language: "kx",
    g2p,
    assets: { metadata: "kx/metadata.json", model: "kx/model.weights" },
  });
  const ok = (body) => ({
    ok: true,
    status: 200,
    json: async () => body,
    arrayBuffer: async () => body,
  });
  const routes = {
    "/tts/kx/metadata.json": ok(kittenMeta()),
    "/tts/kx/model.weights": ok(new Uint8Array([1]).buffer),
    "/tts/kx/voices/ann.bin": ok(voiceBytes(6, 4, 100)),
    "/tts/kx/voices/bob.bin": ok(voiceBytes(6, 4, 200)),
  };
  globalThis.fetch = vi.fn(async (url) => {
    if (!(url in routes)) throw new Error(`unexpected fetch: ${url}`);
    return routes[url];
  });
  const tts = new core.DittliTTS({ language: "kx", assetBase: "/tts/", skipWarmup: true });
  await tts.init();
  return tts;
}

afterEach(() => vi.restoreAllMocks());

describe("DittliTTS with a kitten2 pack", () => {
  it("feeds tokens, the style row for the token count, and speed", async () => {
    const tts = await readyKitten(() => ({ chunks: ["ab"] }));
    const out = await tts.synthesize("x", { speed: 1.25 });
    expect(out.sampleRate).toBe(24000);
    const call = runCalls[0];
    expect(call.tokens).toEqual([0, 43, 44, 10, 0]);
    // 5 tokens -> row 4 of the default voice (Ann, rows filled 100 + row).
    expect(call.style).toEqual([104, 104, 104, 104]);
    expect(call.speed).toBe(1.25);
    expect(call.seed).toBeGreaterThan(0);
    expect(String(engineOpts.at(-1).base)).toBe("/tts/engine/");
    expect(tts.runtime()).toEqual({
      build: "kitten.wasm",
      threads: 1,
      relaxed: false,
      isolated: false,
    });
  });

  it("clamps the style row to the last one and selects voices by name", async () => {
    const tts = await readyKitten(() => ({ chunks: ["abababab"] }));
    await tts.synthesize("x", { speaker: "BOB" });
    expect(runCalls[0].style).toEqual([205, 205, 205, 205]);
  });

  it("joins runs with gap_seconds of silence", async () => {
    const tts = await readyKitten(() => ({ chunks: ["a", "b"] }));
    const out = await tts.synthesize("x");
    // Each run: 4 tokens * 100 samples, spf 50, last frame trimmed by
    // (2 - 1) * 50; the second run also loses its lead frame.
    const gap = 240;
    expect(out.samples.length).toBe(350 + gap + 300);
    expect(out.samples[350 + gap / 2]).toBe(0);
  });

  it("streams the same runs and gaps that synthesize joins", async () => {
    const tts = await readyKitten(() => ({ chunks: ["a", "bb"] }));
    const whole = await tts.synthesize("x");
    const runs = [];
    for await (const r of tts.stream("x")) runs.push(r);
    expect(runs.map((r) => [r.index, r.gap])).toEqual([
      [0, 0],
      [1, 240],
    ]);
    expect(runs[0].phonemes).toEqual([1, 2]);
    const joined = new Float32Array(whole.samples.length);
    let off = 0;
    for (const r of runs) {
      off += r.gap;
      joined.set(r.samples, off);
      off += r.samples.length;
    }
    expect(off).toBe(whole.samples.length);
    expect(joined).toEqual(whole.samples);
  });

  it("rejects an unknown voice", async () => {
    const tts = await readyKitten(() => ({ chunks: ["a"] }));
    await expect(tts.synthesize("x", { speaker: "zed" })).rejects.toThrow(/Unknown voice/);
  });

  it("applies the custom lexicon before G2P, per call over per instance", async () => {
    const seen = [];
    const tts = await readyKitten((text) => {
      seen.push(text);
      return { chunks: ["a"] };
    });
    tts.setLexicon("kx", { PAW: "Pa", TV: "Fernsehen" });
    await tts.synthesize("PAW im TV");
    await tts.synthesize("PAW im TV", { lexicon: { tv: "Glotze" } });
    tts.setLexicon("kx", null);
    await tts.synthesize("PAW im TV");
    expect(seen).toEqual(["Pa im Fernsehen", "Pa im Glotze", "PAW im TV"]);
  });

  it("tunes the engine once per build and reuses the cached tile", async () => {
    localStorage.clear();
    const tts = await readyKitten(() => ({ chunks: ["a"] }));
    await tts._engines.get("kx").warmup();
    expect(localStorage.getItem("dittli-tts:pico-tile:kitten.wasm")).toBe("2");
    runCalls.length = 0;
    await tts._engines.get("kx").warmup();
    expect(runCalls).toHaveLength(1);
  });

  it("lists voices", async () => {
    const tts = await readyKitten(() => ({ chunks: ["a"] }));
    expect(tts.voices().map((v) => v.name)).toEqual(["Ann", "Bob"]);
  });
});
