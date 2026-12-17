// The engine's C ABI wrapped for JavaScript. Used by worker.js (browsers) and, where there are
// no Web Workers (Node), directly by ../src/pico.js on the calling thread.

export class Runner {
  /**
   * @param {WebAssembly.Module} module
   * @param {ArrayBuffer} weights
   * @param {WebAssembly.Memory} [memory] shared memory of the threaded build
   */
  static async create(module, weights, memory) {
    const inst = await WebAssembly.instantiate(module, memory ? { env: { memory } } : {});
    const r = new Runner(inst.exports, memory || inst.exports.memory);
    const w = new Uint8Array(weights);
    const e = r.e;
    const wp = e.kitten_alloc(w.length);
    new Uint8Array(r.buf(), wp, w.length).set(w);
    const ok = e.kitten_load(wp, w.length);
    e.kitten_free(wp, w.length);
    if (ok !== 0) throw new Error("malformed engine weight file");
    return r;
  }

  constructor(exports, memory) {
    this.e = exports;
    this.memory = memory;
  }

  // the buffer object changes when memory grows
  buf() {
    return this.memory.buffer;
  }

  synthesize({ tokens, style, speed = 1, seed = 1 }) {
    const e = this.e;
    const tp = e.kitten_alloc(tokens.length * 4);
    const sp = e.kitten_alloc(256 * 4);
    new Uint32Array(this.buf(), tp, tokens.length).set(tokens);
    new Float32Array(this.buf(), sp, 256).set(style);
    const t0 = performance.now();
    const n = e.kitten_synthesize(tp, tokens.length, sp, speed, seed);
    const ms = performance.now() - t0;
    e.kitten_free(tp, tokens.length * 4);
    e.kitten_free(sp, 256 * 4);
    if (n < 0) throw new Error("no model loaded");
    const wav = new Float32Array(this.buf(), e.kitten_wav(), n).slice();
    const durations = new Uint32Array(this.buf(), e.kitten_durations(), tokens.length).slice();
    return { wav, durations, ms };
  }

  /** Times every convolution tile on this device and keeps the fastest. */
  autotune(req) {
    const e = this.e;
    let best = 0;
    let bestMs = Infinity;
    const ms = [];
    for (let i = 0; i < e.kitten_tile_count(); i++) {
      e.kitten_set_tile(i);
      let m = Infinity;
      for (let r = 0; r < (req.reps || 2); r++) m = Math.min(m, this.synthesize(req).ms);
      ms.push(m);
      if (m < bestMs) {
        bestMs = m;
        best = i;
      }
    }
    e.kitten_set_tile(best);
    return { tile: best, ms };
  }

  setTile(i) {
    this.e.kitten_set_tile(i);
    return i;
  }

  info() {
    return { threads: this.e.kitten_threads(), tiles: this.e.kitten_tile_count() };
  }
}
