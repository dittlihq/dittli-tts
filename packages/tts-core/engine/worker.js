// Runs the engine off the main thread. One script, two roles:
//  - lead: owns the model, answers requests, starts the helpers;
//  - helper: joins the lead's shared memory and parks in the engine's thread pool.
// The lead has to be a worker too: Atomics.wait (used by the pool) is not allowed on the
// main thread.

import { Runner } from "./core.js";

const STACK = 1 << 20;
// a helper that neither starts nor fails by then fails the threaded start (-> single thread)
const HELPER_TIMEOUT_MS = 10000;

let runner;

function alignUp(p, a) {
  return Math.ceil(p / a) * a;
}

async function startHelper({ module, memory, stackTop, tls }) {
  let x;
  try {
    ({ exports: x } = await WebAssembly.instantiate(module, { env: { memory } }));
    x.__stack_pointer.value = stackTop;
    x.__wasm_init_tls(tls);
  } catch (err) {
    postMessage({ type: "helper-error", error: String(err?.message || err) });
    return;
  }
  postMessage({ type: "helper-ready" });
  x.tts_worker(); // never returns
}

async function startLead({ module, weights, threads, url }) {
  const memory =
    threads > 1
      ? new WebAssembly.Memory({ initial: 256, maximum: 16384, shared: true })
      : undefined;
  runner = await Runner.create(module, weights, memory);
  if (threads > 1) {
    const e = runner.e;
    const tlsSize = e.__tls_size.value;
    const tlsAlign = e.__tls_align.value;
    const starts = [];
    for (let i = 1; i < threads; i++) {
      const stack = e.tts_alloc(STACK);
      const tls = alignUp(e.tts_alloc(tlsSize + tlsAlign), tlsAlign);
      const h = new Worker(url, { type: "module" });
      starts.push(
        new Promise((res, rej) => {
          h.onmessage = ({ data }) =>
            data.type === "helper-ready" ? res() : rej(new Error(`helper: ${data.error}`));
          h.onerror = (e) => rej(new Error(`helper: ${e.message || "failed to start"}`));
          setTimeout(() => rej(new Error("helper: start timed out")), HELPER_TIMEOUT_MS);
        }),
      );
      h.postMessage({ type: "helper", module, memory, stackTop: stack + STACK, tls });
    }
    await Promise.all(starts);
    // helpers count themselves on entry to the pool
    const t0 = performance.now();
    while (e.tts_threads() < threads && performance.now() - t0 < 2000) {
      await new Promise((r) => setTimeout(r, 1));
    }
  }
  return runner.info();
}

addEventListener("message", async ({ data }) => {
  if (data.type === "helper") return startHelper(data);
  const { id } = data;
  try {
    let result;
    let transfer = [];
    if (data.type === "init") result = await startLead(data);
    else if (data.type === "synthesize") {
      result = runner.synthesize(data);
      transfer = [result.wav.buffer, result.durations.buffer];
    } else if (data.type === "autotune") result = runner.autotune(data);
    else if (data.type === "tile") result = runner.setTile(data.tile);
    else throw new Error(`unknown request ${data.type}`);
    postMessage({ id, result }, transfer);
  } catch (err) {
    postMessage({ id, error: String(err?.message || err) });
  }
});
