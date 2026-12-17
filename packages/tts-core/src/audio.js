/**
 * Audio helpers: float samples → WAV bytes, and direct playback via
 * Web Audio API.
 *
 * The `DittliTTS` instance owns the `AudioContext` — `PlaybackQueue`
 * takes one as a parameter rather than constructing its own, so that
 * test environments and multi-instance apps don't get a stray context
 * per `play()` call.
 */

import { _abortError } from "./internal.js";

const HEADER_SIZE = 44;

/**
 * Build a WAV file (Float32 → 16-bit PCM) and return its bytes.
 * Mono only — the engine produces a single channel.
 */
export function floatToWav(samples, sampleRate) {
  const numSamples = samples.length;
  const dataSize = numSamples * 2;
  const buf = new ArrayBuffer(HEADER_SIZE + dataSize);
  const view = new DataView(buf);

  const writeAscii = (offset, str) => {
    for (let i = 0; i < str.length; i++) view.setUint8(offset + i, str.charCodeAt(i));
  };

  writeAscii(0, "RIFF");
  view.setUint32(4, 36 + dataSize, true);
  writeAscii(8, "WAVE");
  writeAscii(12, "fmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, 1, true);
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  writeAscii(36, "data");
  view.setUint32(40, dataSize, true);

  let offset = HEADER_SIZE;
  for (let i = 0; i < numSamples; i++) {
    let s = samples[i];
    if (s > 1) s = 1;
    else if (s < -1) s = -1;
    view.setInt16(offset, s < 0 ? s * 0x8000 : s * 0x7fff, true);
    offset += 2;
  }

  return new Uint8Array(buf);
}

export class AudioContextLockedError extends Error {
  constructor(cause) {
    super(
      "AudioContext could not be created — likely blocked by the browser's " +
        "autoplay policy. Call play() from within a user-gesture handler " +
        "(click, tap, keydown).",
    );
    this.name = "AudioContextLockedError";
    if (cause) this.cause = cause;
  }
}

/**
 * Construct an `AudioContext`. Throws `AudioContextLockedError` if the
 * browser refuses (autoplay policy outside a user gesture).
 */
export function createAudioContext() {
  const Ctor = globalThis.AudioContext || globalThis.webkitAudioContext;
  if (!Ctor) {
    throw new Error("Web Audio API not available in this environment. play() is browser-only.");
  }
  try {
    return new Ctor();
  } catch (e) {
    throw new AudioContextLockedError(e);
  }
}

async function _resumeIfSuspended(audioContext) {
  // Resolve the autoplay-policy lock before starting a source, otherwise
  // the first scheduled buffer can play silent or with a clipped onset.
  if (audioContext.state === "suspended") {
    try {
      await audioContext.resume();
    } catch {
      // resume failed; let start() surface a more specific error if it can
    }
  }
}

/**
 * Gapless playback of a sequence of buffers that arrive over time.
 * Each `enqueue()` schedules its buffer to start where the previous one
 * ends; if the producer falls behind, the next buffer starts
 * immediately. `drain()` resolves when the last enqueued buffer has
 * finished; aborting `signal` stops everything and rejects pending
 * `drain()` / `enqueue()` calls.
 */
export class PlaybackQueue {
  constructor({ audioContext, signal }) {
    if (!audioContext) throw new Error("PlaybackQueue requires an audioContext");
    this._ctx = audioContext;
    this._signal = signal;
    this._nextTime = 0;
    this._active = new Set();
    this._idleWaiters = [];
    this._aborted = false;
    this._onAbort = () => this.stop();
    if (signal) signal.addEventListener("abort", this._onAbort, { once: true });
  }

  async enqueue(samples, sampleRate) {
    if (this._aborted || this._signal?.aborted) throw _abortError(this._signal);
    await _resumeIfSuspended(this._ctx);
    if (this._aborted || this._signal?.aborted) throw _abortError(this._signal);
    if (samples.length === 0) return;

    const buffer = this._ctx.createBuffer(1, samples.length, sampleRate);
    buffer.getChannelData(0).set(samples);
    const source = this._ctx.createBufferSource();
    source.buffer = buffer;
    source.connect(this._ctx.destination);

    const now = this._ctx.currentTime ?? 0;
    const when = Math.max(now, this._nextTime);
    this._nextTime = when + samples.length / sampleRate;

    this._active.add(source);
    source.onended = () => {
      this._active.delete(source);
      try {
        source.disconnect();
      } catch {
        // already disconnected
      }
      if (this._active.size === 0) this._wakeIdle();
    };
    source.start(when);
  }

  /** Resolves once every enqueued buffer has finished playing. */
  drain() {
    if (this._aborted || this._signal?.aborted) {
      return Promise.reject(_abortError(this._signal));
    }
    if (this._active.size === 0) {
      this._release();
      return Promise.resolve();
    }
    return new Promise((resolve, reject) => {
      this._idleWaiters.push({ resolve, reject });
    });
  }

  _wakeIdle() {
    const waiters = this._idleWaiters;
    this._idleWaiters = [];
    if (waiters.length > 0) this._release();
    for (const w of waiters) w.resolve();
  }

  /** Stop all scheduled audio. Idempotent. */
  stop() {
    if (this._aborted) return;
    this._aborted = true;
    for (const source of this._active) {
      source.onended = null;
      try {
        source.stop();
      } catch {
        // not started or already stopped
      }
      try {
        source.disconnect();
      } catch {
        // already disconnected
      }
    }
    this._active.clear();
    const waiters = this._idleWaiters;
    this._idleWaiters = [];
    this._release();
    for (const w of waiters) w.reject(_abortError(this._signal));
  }

  _release() {
    this._signal?.removeEventListener("abort", this._onAbort);
  }
}
