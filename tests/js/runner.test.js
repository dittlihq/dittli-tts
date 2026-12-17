/** WasmEngine request bookkeeping with a stand-in worker (no WebAssembly). */

import { describe, expect, it } from "vitest";
import { WasmEngine } from "../../packages/tts-core/src/runner.js";

function idleWorker() {
  return { postMessage() {}, terminate() {} };
}

describe("WasmEngine.terminate", () => {
  it("rejects requests still in flight", async () => {
    const eng = new WasmEngine(idleWorker());
    const pending = eng.synthesize([0, 1, 0], new Float32Array(256));
    eng.terminate();
    await expect(pending).rejects.toThrow(/terminated/);
  });

  it("rejects requests made after it", async () => {
    const eng = new WasmEngine(idleWorker());
    eng.terminate();
    await expect(eng.setTile(1)).rejects.toThrow(/terminated/);
  });
});
