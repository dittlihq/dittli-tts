# Kitten TTS 2 Pico: model switch + custom WASM engine

## Context

The shipped model is a ~1.6 M-param VITS derivative (4.7 MB ONNX per
language, 44.1 kHz, one voice per language). Quality is bounded by model
size, and improving it means more training on our side.

KittenML's **Kitten TTS 2 Pico** is an Apache-2.0, ~7.2 M-param-per-language
model at roughly the same asset size, with 4 voices per language and 8
languages (en, de, es, it, pt-BR, ru, hi, fr). This doc records what we know,
the constraints, and the plan: switch the shipped model to Pico, then
evaluate a custom Rust/WASM inference engine to cut cold start and runtime
size.

This is a plan, not a commitment. Each phase has a measurable gate.

---

## Hard constraints

1. **No GPL code anywhere in the shipped packages or the build pipeline's
   outputs.** This rules out espeak-ng (runtime, WASM build, or linked
   library) and any phonemizer that wraps it. See "G2P" below.
2. **No new HuggingFace runtime dependency** (AGENTS.md invariant 5). Pico
   weights and voice packs are vendored into the npm packages, never fetched
   from HF at runtime. Downloading from HF during development is fine.
3. **Static hosting stays frictionless.** Default path needs no COOP/COEP
   headers (single-threaded WASM SIMD), as decided in PLAN_POST_RTEN.
4. **Public JS API stays.** `play()`, `synthesize()`, `loadLanguage()`,
   `preloadWhenIdle()`, `speaker` option. Output sample rate changes to
   24 kHz; `synthesize()` already returns `sampleRate`.
5. **License hygiene.** Pico weights, voice packs and bundled G2P files are
   Apache-2.0. Add KittenML attribution to NOTICE (ask before touching
   NOTICE, per AGENTS.md). Do **not** use the large `KittenML/kitten-tts-2`
   model: its weights are under the Stellon Labs Community License
   (commercial limit), not Apache.

---

## What Pico is (from `KittenML/kitten-tts-2-pico/config.json`)

StyleTTS2 / Kokoro-style architecture, `"type": "KITTEN2_TINY"`:

- **Text front end:** ALBERT, hidden 384, 12 layers, 6 heads, intermediate
  1024, embedding 128, `num_hidden_groups: 1` (one weight set reused across
  all 12 layers: small on disk, full 12-layer compute).
- **Text encoder / prosody:** `hidden_dim 192`, `n_layer 2`, kernel 5,
  `style_dim 128`, `max_dur 50`. Expect Conv1d + (bi)LSTM duration, F0 and
  energy predictors with AdaIN/AdaLayerNorm conditioning on the style vector.
- **Vocoder:** `istftnet_mini_2`, upsample rates [10, 6], initial channels
  128, 2 resblocks (kernels 3, dilations [1,3,5]), iSTFT n_fft 20, hop 5.
  Much cheaper than our HiFi-GAN (which PLAN_POST_RTEN measured at 60-80 %
  of our inference cost).
- **Tokens:** `n_token 178`, same size as Kokoro's IPA vocabulary.
- **Output:** 24 kHz.
- **Quantization:** int8 = per-output-channel symmetric via
  `DequantizeLinear`; int4 = symmetric, block 128 along input axis, fp16
  scale per block, ~1 % sensitive weights kept int8, float32 activations,
  requires onnxruntime >= 1.20 / opset 21. We are on onnxruntime-web 1.26.

### Verified from the ONNX files (2026-12-17)

- I/O, identical for int8 (opset 17) and int4 (opset 21):
  `input_ids int64 [1, T]`, `style float32 [1, 256]`, `speed float32 [1]`
  -> `waveform float32 [samples]`, `durations int64 [T]`.
- ~3.9k nodes (int4: 4.4k, extra Casts). Notable ops: 154
  `DequantizeLinear`, 5 `LSTM`, 7 `ConvTranspose`, 29 `LayerNormalization`,
  `CumSum`/`Range`/`Resize` (duration expansion), `Sin`/`Cos`/`Atan` (iSTFT
  phase), one `RandomNormalLike` (output is not bit-deterministic).
- Voice packs: `voices_<lang>.npz`, one float32 `[510, 256]` array per voice
  (522 KB). The row is chosen by token count: `pack[min(T - 1, 509)]`.
- Input recipe (kittenml 0.9.9, `kittentts2_tiny/model.py`):
  `[0] + vocab ids + [10] + [0]`; `(`/`)` map to `,`; symbols outside
  `vocab.json` are dropped. Text over 350 phonemes is cut at sentence ends
  into separate runs, joined with 0.15 s of silence. Per run: the end
  token's frames are trimmed (`(durations[-1] - 1) * samples_per_frame`),
  plus 5 ms fades.
- German voices: Anna, Mia (female), Lukas, Paul (male). English:
  Eleanor, Edith, Otis, Frank.

Timing, "hello world" sentence, 45 tokens -> 3.0 s audio, 1 thread:

| Runtime | Session create | Run (warm) |
|---|---|---|
| onnxruntime 1.32 native, int8 | 0.33 s | 209 ms |
| onnxruntime 1.32 native, int4 | 0.36 s | 236 ms |
| onnxruntime-web 1.26 WASM (Node), int8 | 1.5 s | 510-660 ms |
| onnxruntime-web 1.26 WASM (Node), int4 | 1.4 s | 520-700 ms |

Gate (a) passes: the int4 graph loads and runs in onnxruntime-web WASM and
matches native output level (RMS 0.156 both).

### Per-language assets

| File | Size |
|---|---|
| `kitten_tts_2_pico_<lang>.onnx` (int8) | 7.95 MB |
| `kitten_tts_2_pico_<lang>_int4.onnx` | 3.97 MB |
| `voices_<lang>.npz` (4 voices; hi: 2) | 2.09 MB (hi: 1.04 MB) |
| `g2p/` (English only) | 6.43 MB total |
| - `g2p/cmu_misaki_us.json` | 3.42 MB |
| - `g2p/g2p_bart_en_us/model.safetensors` | 3.01 MB |

Voices: English `eleanor, edith, otis, frank` (per config). German names
not yet checked for Pico.

### Package size estimate (unpacked, int4)

| Package | Today | Pico int4, 4 voices | Pico int4, 1 voice |
|---|---|---|---|
| `@dittli/tts-en` | 14.5 MB | ~12.5 MB | ~10.9 MB |
| `@dittli/tts-de` | 4.7 MB | ~6.1 MB + G2P | ~4.5 MB + G2P |

Voice vectors can likely go to fp16 and be split per voice so consumers
load only what they use. Today's English pack is ~6.7 MB gzipped
(cmudict.json compresses 5.3 -> 0.9 MB); the int4 model and BART weights
will compress poorly, so expect a similar transfer size.

---

## G2P (the main open question)

### What training actually used for English (verified)

kittenml's English front end (`frontend/english.py`, "no espeak"):
`tts_norm.normalize` (num2words-based text expansion) -> misaki `en.G2P`
(lexicons `us_gold.json` + `us_silver.json`, spaCy `en_core_web_sm` POS
tags) -> CMUdict in misaki's alphabet (`cmu_misaki_us.json`) -> the BART
(0.75 M params) for words neither knows -> `ɾ`->`T`, `ʔ`->`t` -> FOLD table
-> drop symbols outside `vocab.json`. misaki and the KittenML files are
Apache-2.0. `kittenml` itself depends on espeak-ng / phonemizer for other
languages, so it is a dev-time reference only, never a dependency.

Lexicon sizes: gold 90 k entries (790 POS-dependent), silver 93 k, CMU
125 k of which 76 k are not in gold/silver. Merged: 7.25 MB raw, 1.93 MB
gzip. The plan's 6.43 MB G2P estimate missed the misaki lexicons; the
English pack still lands near today's size (~14 MB raw, ~7 MB gzip).

spaCy is not portable to the browser. The JS port replaces it with a small
heuristic tagger (punctuation, CD, DT, IN, TO, PRP, NNP); POS-dependent
entries fall back to `DEFAULT`. Parity against the Python reference is
measured on a fixed corpus.


Pico consumes IPA-style tokens (178-symbol vocabulary).

**English.** KittenML ships an Apache-2.0 misaki-style dictionary
(`cmu_misaki_us.json`) plus a small BART seq2seq fallback for OOV words.
Port: dictionary lookup in JS, BART exported to ONNX (or into the custom
engine) with a small greedy decode loop. This mirrors what `tts-en` does
today with cmudict + the GRU fallback. Do **not** port misaki's espeak
fallback.

**German.** Pico ships no German G2P files; `config.json` only says
`"phonemizer": "v1"`. KittenML's own pipeline very likely uses espeak-ng
for German. **espeak-ng is GPL-3.0 and is excluded.** Options, in order of
preference:

1. Retarget our rule-based `g2p_de.js` / `german.py` (source of truth
   stays `german.py`, parity test stays) to emit Pico's IPA symbol set.
   Smallest (~13 KB). Risk: mismatches with what Pico was trained on.
2. Add a permissively licensed German pronunciation lexicon on top of the
   rules for common/irregular words. Must check the source license: no GPL;
   share-alike sources (e.g. Wiktionary-derived, CC BY-SA) need a separate
   decision.
3. Train a small German BART/GRU G2P ourselves on a permissively licensed
   lexicon.

**Do not** generate a German dictionary by running espeak-ng offline. The
pronunciation rules and dictionaries come from espeak's GPL data, so the
output's license status is not clean enough for us.

Gate for German: an A/B listening test plus an ASR round-trip (WER) on a
fixed German sentence set, rule-based G2P vs. Pico's own reference
phonemization in Python. If quality is not acceptable, ship English on Pico
first and keep German on the VITS pack.

---

## Speed: time to first sound

Measured 2026-12-17, current German VITS model, onnxruntime 1.29 native,
1 thread (browser WASM is typically 2-3x slower):

| Input | Synthesis | Audio |
|---|---|---|
| 15 phonemes | 55 ms | 1.4 s |
| 40 phonemes | 153 ms | 3.3 s |
| 120 phonemes | 872 ms | 10.3 s |
| Session creation | 2.8 s | - |

Observations:

- `play()` synthesizes the **whole input** before playback starts, so time
  to first sound grows superlinearly with text length. This is the largest
  lever regardless of model.
- Session creation (ORT graph optimization) is the cold-start cost;
  `preloadWhenIdle()` hides it only if it finishes before first use.
- Pico estimate: 1.5-3x slower per chunk than today (more params, cheaper
  vocoder, 24 kHz). Unmeasured.

---

## Plan

### Phase 0: chunked playback (independent of the model)

- `play()` splits text at sentence/clause boundaries, keeps the first chunk
  short, starts playback on chunk 1 and synthesizes chunk n+1 while chunk n
  plays. Cancellation via the existing AbortSignal.
- Ship on the current model. Measure time to first sound before/after.

### Phase 1: Pico on onnxruntime-web (the ONNX layer stays)

- `ort.js` and the shipped `ort-wasm-simd-threaded.wasm` stay unchanged.
- `engine.js`: new feeds (token ids, style vector from the voice pack,
  speed), voice loading, 24 kHz.
- Ships in the existing packages as their next major version (decided
  2026-12-17: no new package names). `@dittli/tts-en` already carries Pico;
  `@dittli/tts-de` follows once German passes the G2P gate.
- Gates: (a) int4 graph loads and runs in onnxruntime-web WASM;
  (b) time to first sound on a mid-range phone with Phase 0 chunking is
  acceptable (target: first chunk under ~0.5 s warm);
  (c) German G2P gate above.
- Try `optimizedModelFilePath` / pre-optimized ONNX at build time to cut
  session creation.

#### Phase 1 status (2026-12-17)

Done, English:

- `tts-core`: `metadata.architecture: "kitten2"` path (`kitten.js`);
  VITS packs unchanged. Multi-voice via the existing `speaker` option,
  `DittliTTS.voices()`. Model-level runs (350 phonemes, 0.15 s gaps) as in
  kittenml; playback still starts after the whole input is synthesized.
- `@dittli/tts-en` (replacing the VITS English pack, to ship as 2.0.0)
  with a JS port of the training front end.
  Parity on a 198-line corpus: 191/196 short lines identical, both long
  paragraphs identical including the run split; 0.33 % of words differ,
  all from the rule tagger standing in for spaCy (some are spaCy errors).
  BART, num2words and tts_norm ports are exact on their test sets.
- `scripts/build_kitten_pack.py` builds the assets from the Pico repo.

End to end (onnxruntime-web 1.26 WASM in Node, 1 thread, same machine):

| | Pico int4 (`tts-en` 2.x) | VITS (`tts-en` 0.6) |
|---|---|---|
| init (load + warmup) | 1.6 s | 3.9 s |
| "Hello there." | 194 ms -> 1.05 s audio | 68 ms -> 1.44 s |
| 13-word sentence | 479 ms -> 3.65 s (RTF 0.13) | 296 ms -> 5.49 s (RTF 0.05) |

JS and Python `generate()` give the same audio length for the same text
(87,600 samples), and Whisper base.en transcribes the JS output word for
word ("Hello there, this is a test of the new voice, running in the
browser."), same as the Python reference.

Package size: 15 MB unpacked (model 4.0, lexicon 8.5, BART 1.5, voices
4 x 0.26). Over the earlier estimate because of the misaki lexicons;
trimming CMU entries that gold/silver already cover is the next cut.

### German G2P gate (2026-12-17): passes

Pico's German was trained on espeak-ng `de` (misaki `EspeakG2P`, no text
normalisation, v1 vocab). Option 1 of the plan was taken: a new rule-based
G2P, `src/dittli_tts/text/german_kitten.py` (source of truth) mirrored by
`packages/tts-de/src/g2p_de.js` (word tables generated into
`g2p_de_rules.json`, parity test on 1,000+ words and 206 sentences).
espeak was run only at development time, as the reference to measure
against; no espeak data or output ships. `german.py` stays as the VITS
training G2P.

The rules write espeak's phoneme set: vowel length, stress marks before the
vowel, schwa / ɜ reduction, r / ɾ / ɐ, final devoicing, prefix splitting,
a list of common compound heads, derivational suffixes, number words split
the way espeak reads them, plus a 250-entry hand-written lexicon (function
words, loanwords).

ASR round trip (Pico de int4, Whisper small, German forced), 100-sentence
sets written for this; the held-out set was not used for tuning until one
round of general fixes after its first measurement:

| Phonemes from | Tuning set, Anna | Held-out, Anna | Held-out, Lukas |
|---|---|---|---|
| espeak-ng (training reference) | 3.82 % | 4.18 % | 4.32 % |
| new rules (`german_kitten`) | 3.99 % | 4.18 % | 3.91 % |
| old `german.py`, symbols mapped | 17.6 % | | |

Phoneme agreement with espeak on the held-out set: 93 % of words identical
ignoring stress marks (81 % including them), 2.3 % phoneme error rate.
Most remaining differences are compounds outside the head list, loanword
stress, and words where espeak itself is wrong (Blumen, Hotel, Fußball).
Pico output has run-to-run noise (RandomNormalLike), so differences of
~0.5 points are not meaningful.

End to end in Node (onnxruntime-web WASM, `DittliTTS`): init 2.9 s, about
0.15 s compute per second of audio, all 4 voices; Whisper transcribes the
JS output correctly including numbers, "€" and "%".

Known gaps: no general compound splitting (only listed heads), `Str.`
inside words ("Hauptstr.") not expanded, `„`/`–` dropped as in training.

Open:

- Gate (b) on a real mid-range phone.
- NOTICE attribution for KittenML / misaki / the BART G2P (needs approval).
- BART decode has no KV cache (~55 ms/word in Node); only hit for words
  in neither misaki nor CMU.

### Phase 2: custom Rust -> WASM engine (experiment)

Motivation: `ort-wasm-simd-threaded.wasm` is 12.4 MB, three times the Pico
int4 model, and ORT's load-time graph optimization dominates cold start. A
fixed-architecture engine could be a few hundred KB, load weights directly
(int4 kept packed), and stream vocoder output.

Lesson from the rten spike (PLAN_POST_RTEN): small runtime, but slower
inference and graph workarounds. The custom engine has to win on speed
too, not just size.

Kernels needed (~15): embedding, matmul (fp32 + int4/int8 dequant-on-the-fly,
WASM SIMD128), layernorm, GELU (`gelu_new`), softmax attention, Conv1d,
ConvTranspose1d, (bi)LSTM, AdaIN / AdaLayerNorm, instance norm, duration
expansion, LeakyReLU, iSTFT (n_fft 20, hop 5).

Steps:

1. Reference: run Pico ONNX natively (onnxruntime) on a fixed sentence set,
   dump intermediate tensors per block.
2. Inspect the graph (op list, shapes, I/O names); record here.
3. Port block by block in Rust, checking each block against the reference
   (max abs error tolerance per block, then end-to-end waveform + ASR WER).
4. Build with `wasm-pack`, SIMD enabled, single-threaded.
5. Benchmark against Phase 1 on the same browsers/devices: WASM size, cold
   start, first-chunk latency, RTF, peak memory.

Gate: replaces the ONNX layer only if it beats ORT on cold start and is at
least on par on first-chunk latency. Otherwise it stays a recorded spike.

Before writing it, check whether KittenML's C++ runtime (their llama.cpp
fork, `kitten-tts-2-cpp`) supports Pico, builds to WASM, and is under a
non-GPL license.

#### Phase 2 results (2026-12-17): engine passes the gate

Pre-checks: `kitten-tts-2-cpp` (MIT) targets the large KittenTTS 2 LLM with
a LibTorch decoder and has no Pico path; KittenTTS-web uses ORT-web. So a
custom engine.

Reference: kittenml 0.9.9 (Apache-2.0) ships a PyTorch definition of Pico
(`kittentts2_tiny/torch_model.py`, `networks/`) whose weight names match the
published fp32 `kitten_tts_2_pico_<lang>.safetensors`. The ONNX graph's
initializer names are obfuscated, so the engine takes its weights from the
safetensors, not the ONNX file (`scripts/export_kitten_engine.py`).

`crates/kitten-engine`: Rust, no crates, C ABI (no wasm-bindgen / wasm-pack).
`scripts/dump_kitten_reference.py` dumps every block with the noise zeroed;
`tests/reference.rs` matches all blocks up to the decoder within 2e-6
relative and the generator within 3e-4. The harmonic source's STFT phase is
compared only on bins with energy: on silent bins it is rounding noise in
both implementations.

Findings while porting:

- The SineGen random initial phase never reaches the output: the linear
  downsampling by 300 samples points between samples 149 and 150 of each
  frame, never sample 0. The source reduces to a piecewise-linear phase
  between frame centres, computed here in cycles with f64 across frames.
- The nine per-harmonic noises pass through `l_linear`, so they are one
  Gaussian of std `|w|`: one random number per sample instead of nine.
- In WASM, slice bounds checks in the conv inner loop cost about 40 %;
  the tile kernel runs on raw pointers behind one assertion per call.

Weights: blockwise symmetric int4 (block 32, f16 scales, MSE-searched scale
per block) for every matrix and kernel of 4096+ values, f32 for the rest;
dequantized to f32 at load. German file 4.3 MB (ONNX int4 4.0 MB).
Whisper-small WER on the 100 held-out German sentences (Anna, engine
output with noise on): f32 4.74 %, int4 4.46 %; ORT int4 on the same set
was 4.18 %. Run-to-run noise is about +-0.5 points, so int4 costs nothing
measurable.

Speed, one thread, same machine, interleaved runs, f32 weights in Node 22:

| | engine | onnxruntime-web 1.26 int4 |
|---|---|---|
| module size | 156 KB | 12.4 MB |
| cold start (instantiate + load) | 57-69 ms | 1.85-1.95 s |
| 4.5 s of audio, min / median | 691 / 797 ms | 891 / 1054 ms |
| 1.1 s of audio, min / median | 129 / 132 ms | 231 / 233 ms |

In headless Chromium with int4 weights, the 7.4 s audiobook-title
example: engine 1.27-1.66 s, ORT-web 3.0 s; ready (download, load, one
warm-up run) 0.46-0.92 s vs 3.7 s. Without a warm-up run the first
request is about 40 % slower while V8 tiers up the kernels.

Open:

- Wire into `@dittli/tts-core` as the default backend for kitten2 packs,
  ship `engine.wasm` + `<lang>.weights` instead of `model.onnx`, keep ORT
  for the VITS packs.
- English weights and the English WER check (same pipeline).
- Firefox and Safari numbers, a mid-range phone.
- Kernel headroom: relaxed-SIMD FMA where available; im2col packing for
  the 32-channel k=11 convs (a fifth of the time).

### Time to first sound (2026-12-17)

Target: a mid-range phone. Three changes, all measured in headless Chromium on the 4-core dev
machine with the German int4 weights.

**Threads, with a fallback.** `par_for` (crates/kitten-engine/src/par.rs) spreads conv/linear tiles,
snake, AdaIN, the two LSTM directions, the ALBERT heads and the harmonic source over helper
workers on shared memory. The threaded build needs `crossOriginIsolated` (COOP/COEP headers);
without them `js/engine.js` loads the single-thread build. Both run in a worker, so synthesis never
blocks the page. Output is bit-identical for any thread count.

| 6.15 s of audio | synthesis |
|---|---|
| 1 thread, simd128 | 705 ms |
| 1 thread, relaxed SIMD | 580 ms |
| 2 threads, relaxed | 400 ms |
| 4 threads, relaxed | 290 ms |

**Relaxed SIMD and tile autotuning.** `f32x4.relaxed_madd` (fused where the CPU has FMA) is picked
by a validation probe. The FMA path changes rounding (waveform SNR vs the plain build about 16 dB,
the same order as plain f32 vs PyTorch, 22 dB, since the vocoder phase is sensitive), but German
int4 Whisper WER on the 100 held-out sentences is unchanged at 4.46%. `autotune()` times the four
conv register tiles on the device; pages cache the winner per build.

**Run-by-run playback without seams.** `stream()` in tts-core yields each run (at most 350
phonemes, cut at sentence ends) as soon as it is ready; `play()` starts it on the AudioContext
clock and schedules each later run on the exact sample where the previous run plus the 0.15 s gap
ends. The audio is the same as `synthesize()`, which now joins the same runs. The first run is held
back only when the speed measured on it says a later run would be late. An overlong sentence now
splits after its last clause mark (`,;:`, dashes become commas in the G2P) before falling back to
a word gap, so a mid-sentence cut lands where a speaker would pause anyway.

Test page: 34 s chapter text, single-thread fallback, first sound 1.21 s after the click vs 4.41 s
when synthesising the whole text first. Engine ready in 0.38 s with a cached tile.

Open: phone numbers (threads on big.LITTLE, relaxed SIMD on ARM), thread count heuristic (now
min(4, cores - 1)), wiring the engine into tts-core as the kitten2 backend.

### Release state (2026-12-17): 2.0.0 ready, not published

- tts-core runs kitten2 packs on the engine (worker; threads when isolated;
  in-process in Node). VITS support and onnxruntime-web are removed.
- Packs ship `model.weights` (int4); `build_kitten_pack.py` writes them and
  reproduces the committed German assets byte for byte.
- English engine int4: Whisper-small WER 1.45% on 50 held-out sentences
  (f32 engine 1.66%; remaining errors are digits vs words). German int4:
  4.46% on 100.
- `npm run test:publish` (en and de): tarballs install and synthesise
  correctly in Node; tts-core 264 KB, tts-de 4.7 MB, tts-en 8.2 MB.
- Browser end to end through tts-core: threaded build with COOP/COEP
  (3 threads), single-thread without; `stream()` and `synthesize()` agree.

- NOTICE credits KittenML, misaki and CMUdict in the repository and all
  three packages.

Still open before `npm publish`: numbers on real phones.

### Phase 3: Kitten only (done in 2.0.0)

Instead of a transition period, 2.0.0 drops the TinyTTS-derived code: the
VITS model and runtime path, the Python training and inference package,
checkpoints, tools and their docs. The Python side keeps only the German
G2P source of truth, its tests and the build scripts, and is not
published to PyPI. Everything removed is in the git history before this
change.

---

## Prerequisites for the next session

- **huggingface.co must be reachable** from the dev environment (model
  files, safetensors, voice packs, G2P files). Development-time only.
- Rust toolchain + `wasm-pack` for Phase 2.

## Sources

- https://huggingface.co/KittenML/kitten-tts-2-pico (model card, files, config.json)
- https://huggingface.co/KittenML/kitten-tts-2-nano (for comparison)
- https://github.com/KittenML/KittenTTS
- docs/2026-05-19_PLAN_POST_V040.md, docs/2026-05-27_PLAN_POST_RTEN.md
