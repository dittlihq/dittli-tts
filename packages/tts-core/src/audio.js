/**
 * Audio helpers: float samples → WAV bytes, and direct playback via
 * Web Audio API.
 *
 * The `DittliTTS` instance owns the `AudioContext` — `playStream`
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

/**
 * Seconds to hold back the first run so that, at the synthesis speed measured on it, every later
 * run is ready before its turn. Run lengths are estimated from phoneme counts.
 */
export function startDelay(first, margin = 1.25) {
  const secs = first.samples.length / first.sampleRate;
  if (first.phonemes.length < 2 || secs <= 0) return 0;
  const perPhoneme = secs / first.phonemes[0];
  const rtf = (first.ms / 1000 / secs) * margin;
  const gap = (first.gap || 0) / first.sampleRate || 0.15;
  let synth = 0; // synthesis time from now until run k is ready
  let played = secs; // audio before run k starts, counted from the first sample
  let delay = 0;
  for (let k = 1; k < first.phonemes.length; k++) {
    const a = first.phonemes[k] * perPhoneme;
    synth += rtf * a;
    played += gap;
    delay = Math.max(delay, synth - played);
    played += a;
  }
  return delay;
}

/**
 * Plays an async iterable of runs (`{ samples, sampleRate, gap, phonemes, ms }`) back to back,
 * each one starting on the exact sample where the previous run plus its gap ends, so the result
 * sounds the same as playing the joined buffer. Playback starts with the first run; if a later run
 * is late anyway, it starts as soon as it arrives (a longer pause, never a cut).
 */
export async function playStream({ runs, audioContext, signal }) {
  if (!audioContext) throw new Error("playStream requires an audioContext");
  if (signal?.aborted) throw _abortError(signal);
  if (audioContext.state === "suspended") {
    try {
      await audioContext.resume();
    } catch {
      // let start() report it
    }
  }
  const sources = [];
  const stopAll = () => {
    for (const s of sources) {
      try {
        s.stop();
        s.disconnect();
      } catch {
        // already stopped
      }
    }
  };
  signal?.addEventListener("abort", stopAll, { once: true });
  try {
    let at = 0; // context time where the next run's gap begins
    let ended;
    for await (const run of runs) {
      if (signal?.aborted) throw _abortError(signal);
      const buffer = audioContext.createBuffer(1, Math.max(1, run.samples.length), run.sampleRate);
      buffer.getChannelData(0).set(run.samples);
      const src = audioContext.createBufferSource();
      src.buffer = buffer;
      src.connect(audioContext.destination);
      const now = audioContext.currentTime;
      let when;
      if (run.index === 0) {
        // a little lead so the first buffer is not clipped by output latency
        when = now + 0.02 + startDelay(run);
      } else {
        when = Math.max(at + run.gap / run.sampleRate, now + 0.02);
      }
      ended = new Promise((resolve) => {
        src.onended = resolve;
      });
      src.start(when);
      at = when + run.samples.length / run.sampleRate;
      sources.push(src);
    }
    if (!ended) return;
    await new Promise((resolve, reject) => {
      ended.then(resolve);
      if (signal?.aborted) reject(_abortError(signal));
      signal?.addEventListener("abort", () => reject(_abortError(signal)), { once: true });
    });
  } finally {
    signal?.removeEventListener("abort", stopAll);
    for (const s of sources) {
      try {
        s.disconnect();
      } catch {
        // already disconnected
      }
    }
  }
}
