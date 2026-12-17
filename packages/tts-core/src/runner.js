// Main-thread handle for the WebAssembly engine. Picks the build for this browser:
//  - threads only when the page is cross-origin isolated (COOP/COEP headers), since shared
//    WebAssembly memory needs SharedArrayBuffer; otherwise the single-thread build, still in a
//    worker so synthesis never blocks the page;
//  - relaxed SIMD (fused multiply-add) when the browser validates it.
// Without Web Workers (Node) the engine runs on the calling thread.

import { Runner } from "../engine/core.js";

// (module (func (result v128) v128.const 0 v128.const 0 v128.const 0 f32x4.relaxed_madd))
const RELAXED_PROBE = (() => {
  const c = [0xfd, 0x0c, ...new Array(16).fill(0)];
  const body = [0x00, ...c, ...c, ...c, 0xfd, 0x85, 0x02, 0x0b];
  const header = [0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00];
  const types = [0x01, 0x05, 0x01, 0x60, 0x00, 0x01, 0x7b];
  const funcs = [0x03, 0x02, 0x01, 0x00];
  const code = [0x0a, body.length + 2, 0x01, body.length, ...body];
  return new Uint8Array([...header, ...types, ...funcs, ...code]);
})();

async function compile(url) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`${url}: HTTP ${res.status}`);
  // compileStreaming needs the application/wasm type, which not every server sends
  if (res.headers.get("content-type")?.startsWith("application/wasm")) {
    return WebAssembly.compileStreaming(res);
  }
  return WebAssembly.compile(await res.arrayBuffer());
}

export function detect() {
  const threads =
    globalThis.crossOriginIsolated === true && typeof SharedArrayBuffer !== "undefined";
  const relaxed = WebAssembly.validate(RELAXED_PROBE);
  return { threads, relaxed };
}

/** Default helper count: phones have big.LITTLE cores, so more than 4 rarely pays. */
export function defaultThreads() {
  return Math.max(1, Math.min(4, (globalThis.navigator?.hardwareConcurrency || 2) - 1));
}

export class WasmEngine {
  /**
   * @param {object} o
   * @param {string|URL} o.base   directory holding dittli*.wasm and worker.js (relative to the page)
   * @param {ArrayBuffer} o.weights  engine weight file
   * @param {number} [o.threads]  total threads; ignored (1) without cross-origin isolation
   * @param {boolean} [o.relaxed] allow the relaxed-SIMD build (default: when supported)
   */
  static async create({ base, weights, threads, relaxed }) {
    const caps = detect();
    const dir = new URL(base, globalThis.location?.href);
    if (typeof Worker === "undefined") {
      const name = caps.relaxed && relaxed !== false ? "dittli-relaxed.wasm" : "dittli.wasm";
      const runner = await Runner.create(await compile(new URL(name, dir)), weights);
      const eng = new WasmEngine(null, runner);
      eng.info = {
        ...runner.info(),
        build: name,
        isolated: false,
        relaxed: name !== "dittli.wasm",
      };
      return eng;
    }
    const n = caps.threads ? (threads ?? defaultThreads()) : 1;
    const useRelaxed = caps.relaxed && relaxed !== false;
    if (n > 1) {
      // keep a copy: a failed threaded start falls back to one thread
      const copy = weights.slice(0);
      try {
        return await WasmEngine.#start(dir, copy, n, useRelaxed, caps);
      } catch {
        return WasmEngine.#start(dir, weights, 1, useRelaxed, caps);
      }
    }
    return WasmEngine.#start(dir, weights, 1, useRelaxed, caps);
  }

  static async #start(dir, weights, n, useRelaxed, caps) {
    const name = `dittli${n > 1 ? "-mt" : ""}${useRelaxed ? "-relaxed" : ""}.wasm`;
    const module = await compile(new URL(name, dir));
    const url = new URL("worker.js", dir).href;
    const eng = new WasmEngine(new Worker(url, { type: "module" }));
    try {
      const info = await eng.#call({ type: "init", module, weights, threads: n, url }, [weights]);
      eng.info = { ...info, build: name, isolated: caps.threads, relaxed: useRelaxed };
    } catch (e) {
      eng.terminate();
      throw e;
    }
    return eng;
  }

  #worker;
  #runner;
  #next = 1;
  #pending = new Map();

  constructor(worker, runner = null) {
    this.#worker = worker;
    this.#runner = runner;
    if (!worker) return;
    worker.onmessage = ({ data }) => {
      const p = this.#pending.get(data.id);
      if (!p) return;
      this.#pending.delete(data.id);
      if (data.error) p.reject(new Error(data.error));
      else p.resolve(data.result);
    };
    worker.onerror = (ev) => {
      ev.preventDefault?.();
      this.#rejectPending(ev.message || "engine worker failed");
    };
  }

  #rejectPending(message) {
    for (const p of this.#pending.values()) p.reject(new Error(message));
    this.#pending.clear();
  }

  #call(msg, transfer = []) {
    if (this.#runner) return this.#local(msg);
    if (!this.#worker) return Promise.reject(new Error("engine terminated"));
    const id = this.#next++;
    return new Promise((resolve, reject) => {
      this.#pending.set(id, { resolve, reject });
      this.#worker.postMessage({ ...msg, id }, transfer);
    });
  }

  async #local(msg) {
    const r = this.#runner;
    if (msg.type === "synthesize") return r.synthesize(msg);
    if (msg.type === "autotune") return r.autotune(msg);
    if (msg.type === "tile") return r.setTile(msg.tile);
    throw new Error(`unknown request ${msg.type}`);
  }

  /** @returns {Promise<{wav: Float32Array, durations: Uint32Array, ms: number}>} */
  synthesize(tokens, style, { speed = 1, seed = 1 } = {}) {
    // seed 0 turns the excitation noise off; the model is trained with it on
    return this.#call({
      type: "synthesize",
      tokens: Uint32Array.from(tokens),
      style: Float32Array.from(style),
      speed,
      seed,
    });
  }

  /** Times each convolution tile on this device on one synthesis and keeps the fastest. */
  autotune(tokens, style, { reps = 2 } = {}) {
    return this.#call({
      type: "autotune",
      tokens: Uint32Array.from(tokens),
      style: Float32Array.from(style),
      speed: 1,
      seed: 1,
      reps,
    });
  }

  /** Selects a tile found earlier by `autotune` (e.g. cached per device). */
  setTile(tile) {
    return this.#call({ type: "tile", tile });
  }

  terminate() {
    this.#worker?.terminate();
    this.#worker = null;
    this.#runner = null;
    this.#rejectPending("engine terminated");
  }
}
