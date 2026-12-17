// Runs the engine off the main thread. One script, two roles:
//  - lead: owns the model, answers synthesis requests, starts the helpers;
//  - helper: joins the lead's shared memory and parks in the engine's thread pool.
// The lead has to be a worker too: Atomics.wait (used by the pool) is not allowed on the
// main thread.

const STACK = 1 << 20;

let e; // lead instance exports
let buf; // () => current memory buffer (it is replaced when memory grows)

function alignUp(p, a) {
  return Math.ceil(p / a) * a;
}

async function startHelper({ module, memory, stackTop, tls }) {
  const { exports: x } = await WebAssembly.instantiate(module, { env: { memory } });
  x.__stack_pointer.value = stackTop;
  x.__wasm_init_tls(tls);
  postMessage({ type: "helper-ready" });
  x.kitten_worker(); // never returns
}

async function startLead({ module, weights, threads, url }) {
  let memory;
  if (threads > 1) {
    memory = new WebAssembly.Memory({ initial: 256, maximum: 16384, shared: true });
  }
  const inst = await WebAssembly.instantiate(module, memory ? { env: { memory } } : {});
  e = inst.exports;
  buf = () => (memory || e.memory).buffer;
  const w = new Uint8Array(weights);
  const wp = e.kitten_alloc(w.length);
  new Uint8Array(buf(), wp, w.length).set(w);
  if (e.kitten_load(wp, w.length) !== 0) throw new Error("malformed weight file");
  e.kitten_free(wp, w.length);

  if (threads > 1) {
    const tlsSize = e.__tls_size.value;
    const tlsAlign = e.__tls_align.value;
    const starts = [];
    for (let i = 1; i < threads; i++) {
      const stack = e.kitten_alloc(STACK);
      const tls = alignUp(e.kitten_alloc(tlsSize + tlsAlign), tlsAlign);
      const h = new Worker(url, { type: "module" });
      starts.push(
        new Promise((res, rej) => {
          h.onmessage = res;
          h.onerror = rej;
        }),
      );
      h.postMessage({ type: "helper", module, memory, stackTop: stack + STACK, tls });
    }
    await Promise.all(starts);
    // helpers count themselves on entry to the pool
    const t0 = performance.now();
    while (e.kitten_threads() < threads && performance.now() - t0 < 2000) {
      await new Promise((r) => setTimeout(r, 1));
    }
  }
  return { threads: e.kitten_threads(), tiles: e.kitten_tile_count() };
}

function synthesize({ tokens, style, speed, seed }) {
  const tp = e.kitten_alloc(tokens.length * 4);
  const sp = e.kitten_alloc(256 * 4);
  new Uint32Array(buf(), tp, tokens.length).set(tokens);
  new Float32Array(buf(), sp, 256).set(style);
  const t0 = performance.now();
  const n = e.kitten_synthesize(tp, tokens.length, sp, speed, seed);
  const ms = performance.now() - t0;
  e.kitten_free(tp, tokens.length * 4);
  e.kitten_free(sp, 256 * 4);
  if (n < 0) throw new Error("no model loaded");
  const wav = new Float32Array(buf(), e.kitten_wav(), n).slice();
  const durations = new Uint32Array(buf(), e.kitten_durations(), tokens.length).slice();
  return { wav, durations, ms };
}

// Times every convolution tile on this device and keeps the fastest.
function autotune(req) {
  let best = 0;
  let bestMs = Infinity;
  const ms = [];
  for (let i = 0; i < e.kitten_tile_count(); i++) {
    e.kitten_set_tile(i);
    let m = Infinity;
    for (let r = 0; r < (req.reps || 2); r++) m = Math.min(m, synthesize(req).ms);
    ms.push(m);
    if (m < bestMs) {
      bestMs = m;
      best = i;
    }
  }
  e.kitten_set_tile(best);
  return { tile: best, ms };
}

addEventListener("message", async ({ data }) => {
  if (data.type === "helper") return startHelper(data);
  const { id } = data;
  try {
    let result;
    let transfer = [];
    if (data.type === "init") result = await startLead(data);
    else if (data.type === "synthesize") {
      result = synthesize(data);
      transfer = [result.wav.buffer, result.durations.buffer];
    } else if (data.type === "autotune") result = autotune(data);
    else if (data.type === "tile") {
      e.kitten_set_tile(data.tile);
      result = data.tile;
    } else throw new Error(`unknown request ${data.type}`);
    postMessage({ id, result }, transfer);
  } catch (err) {
    postMessage({ id, error: String(err?.message || err) });
  }
});
