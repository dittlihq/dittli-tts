import { AudioContextLockedError, floatToWav } from "@dittli/tts-core";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import { createAudioContext, PlaybackQueue } from "../../packages/tts-core/src/audio.js";

describe("floatToWav", () => {
  it("emits a valid RIFF/WAVE header", () => {
    const samples = new Float32Array([0, 0.5, -0.5, 1]);
    const wav = floatToWav(samples, 16000);
    const view = new DataView(wav.buffer);

    // "RIFF" + "WAVE"
    expect(String.fromCharCode(...wav.slice(0, 4))).toBe("RIFF");
    expect(String.fromCharCode(...wav.slice(8, 12))).toBe("WAVE");
    expect(String.fromCharCode(...wav.slice(12, 16))).toBe("fmt ");
    expect(String.fromCharCode(...wav.slice(36, 40))).toBe("data");

    // PCM, mono, 16-bit
    expect(view.getUint16(20, true)).toBe(1);
    expect(view.getUint16(22, true)).toBe(1);
    expect(view.getUint16(34, true)).toBe(16);

    expect(view.getUint32(24, true)).toBe(16000);
    expect(view.getUint32(28, true)).toBe(16000 * 2);

    // Total size 44 header + 4 samples × 2 bytes
    expect(wav.byteLength).toBe(44 + 8);
    expect(view.getUint32(40, true)).toBe(8);
  });

  it("clips samples outside [-1, 1]", () => {
    const samples = new Float32Array([2, -2, 1, -1]);
    const wav = floatToWav(samples, 8000);
    const view = new DataView(wav.buffer);
    // 2 → +1 → 0x7fff
    expect(view.getInt16(44, true)).toBe(0x7fff);
    // -2 → -1 → -0x8000
    expect(view.getInt16(46, true)).toBe(-0x8000);
    expect(view.getInt16(48, true)).toBe(0x7fff);
    expect(view.getInt16(50, true)).toBe(-0x8000);
  });
});

describe("createAudioContext", () => {
  let savedCtor;
  beforeEach(() => {
    savedCtor = globalThis.AudioContext;
  });
  afterEach(() => {
    globalThis.AudioContext = savedCtor;
    globalThis.webkitAudioContext = undefined;
  });

  it("returns an AudioContext instance", () => {
    const ctx = createAudioContext();
    expect(ctx).toBeInstanceOf(savedCtor);
  });

  it("falls back to webkitAudioContext", () => {
    globalThis.AudioContext = undefined;
    globalThis.webkitAudioContext = savedCtor;
    const ctx = createAudioContext();
    expect(ctx).toBeInstanceOf(savedCtor);
  });

  it("throws when no AudioContext is available", () => {
    globalThis.AudioContext = undefined;
    globalThis.webkitAudioContext = undefined;
    expect(() => createAudioContext()).toThrow(/Web Audio API not available/);
  });

  it("wraps construction failures in AudioContextLockedError", () => {
    class BrokenCtx {
      constructor() {
        throw new Error("autoplay blocked");
      }
    }
    globalThis.AudioContext = BrokenCtx;
    expect(() => createAudioContext()).toThrow(AudioContextLockedError);
  });
});

// Sources only end when the test calls end(); records start times.
class ManualSource {
  constructor(ctx) {
    this._ctx = ctx;
    this.onended = null;
    this.startedAt = null;
    this.stopped = false;
  }
  connect() {}
  disconnect() {}
  start(when = 0) {
    this.startedAt = when;
    this._ctx.sources.push(this);
  }
  stop() {
    this.stopped = true;
  }
  end() {
    this.onended?.();
  }
}

class ManualCtx {
  constructor() {
    this.state = "running";
    this.destination = {};
    this.currentTime = 0;
    this.sources = [];
    this._resumeCount = 0;
  }
  createBuffer(_c, length, sampleRate) {
    const data = new Float32Array(length);
    return { numberOfChannels: 1, length, sampleRate, getChannelData: () => data };
  }
  createBufferSource() {
    return new ManualSource(this);
  }
  async resume() {
    this._resumeCount++;
    this.state = "running";
  }
}

describe("PlaybackQueue", () => {
  it("plays through to onended with the default stub", async () => {
    const queue = new PlaybackQueue({ audioContext: new globalThis.AudioContext() });
    await queue.enqueue(new Float32Array(16), 16000);
    await queue.drain();
  });

  it("schedules buffers back to back", async () => {
    const ctx = new ManualCtx();
    ctx.currentTime = 2;
    const queue = new PlaybackQueue({ audioContext: ctx });
    await queue.enqueue(new Float32Array(8000), 8000);
    await queue.enqueue(new Float32Array(4000), 8000);
    await queue.enqueue(new Float32Array(8000), 8000);
    expect(ctx.sources.map((s) => s.startedAt)).toEqual([2, 3, 3.5]);
  });

  it("starts immediately after an underrun", async () => {
    const ctx = new ManualCtx();
    const queue = new PlaybackQueue({ audioContext: ctx });
    await queue.enqueue(new Float32Array(8000), 8000);
    ctx.sources[0].end();
    ctx.currentTime = 5;
    await queue.enqueue(new Float32Array(8000), 8000);
    expect(ctx.sources[1].startedAt).toBe(5);
  });

  it("drain() resolves only after the last buffer ends", async () => {
    const ctx = new ManualCtx();
    const queue = new PlaybackQueue({ audioContext: ctx });
    await queue.enqueue(new Float32Array(8), 8000);
    await queue.enqueue(new Float32Array(8), 8000);
    let done = false;
    const drained = queue.drain().then(() => {
      done = true;
    });
    ctx.sources[0].end();
    await Promise.resolve();
    expect(done).toBe(false);
    ctx.sources[1].end();
    await drained;
    expect(done).toBe(true);
  });

  it("drain() resolves immediately when nothing was enqueued", async () => {
    const queue = new PlaybackQueue({ audioContext: new ManualCtx() });
    await queue.drain();
  });

  it("rejects when the signal is already aborted", async () => {
    const controller = new AbortController();
    controller.abort();
    const queue = new PlaybackQueue({ audioContext: new ManualCtx(), signal: controller.signal });
    await expect(queue.enqueue(new Float32Array(8), 8000)).rejects.toMatchObject({
      name: "AbortError",
    });
    await expect(queue.drain()).rejects.toMatchObject({ name: "AbortError" });
  });

  it("resumes a suspended AudioContext before starting", async () => {
    const ctx = new ManualCtx();
    ctx.state = "suspended";
    const queue = new PlaybackQueue({ audioContext: ctx });
    await queue.enqueue(new Float32Array(8), 8000);
    expect(ctx._resumeCount).toBe(1);
    expect(ctx.state).toBe("running");
  });

  it("throws when audioContext is missing", () => {
    expect(() => new PlaybackQueue({})).toThrow(/audioContext/);
  });

  it("abort stops every scheduled source and rejects drain()", async () => {
    const ctx = new ManualCtx();
    const controller = new AbortController();
    const queue = new PlaybackQueue({ audioContext: ctx, signal: controller.signal });
    await queue.enqueue(new Float32Array(8), 8000);
    await queue.enqueue(new Float32Array(8), 8000);
    const drained = queue.drain();
    controller.abort();
    await expect(drained).rejects.toMatchObject({ name: "AbortError" });
    expect(ctx.sources.every((s) => s.stopped)).toBe(true);
  });

  it("stop() halts playback without a signal", async () => {
    const ctx = new ManualCtx();
    const queue = new PlaybackQueue({ audioContext: ctx });
    await queue.enqueue(new Float32Array(8), 8000);
    queue.stop();
    expect(ctx.sources[0].stopped).toBe(true);
  });
});
