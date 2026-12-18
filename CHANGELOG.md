# Changelog

All notable changes to this project are documented here. The format is based on
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the npm packages
(`@dittli/tts-core`, `@dittli/tts-en`, `@dittli/tts-de`) follow
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

For the narrative behind these releases — decisions, dead ends, and gotchas —
see [`docs/HISTORY.md`](docs/HISTORY.md).

## [2.0.0] — unreleased

All three npm packages move to 2.0.0 (breaking: different model, 24 kHz, new
runtime, new asset layout). Release candidates (`2.0.0-rc.N`) are published
under the npm `next` tag: `npm install @dittli/tts-core@next @dittli/tts-en@next`.
The language packs' peer range `^2.0.0-rc.1` accepts the candidates and 2.0.x.

### Changed
- **`@dittli/tts-core` runs the packs on its own engine** instead of
  onnxruntime-web: a dependency-free Rust/WebAssembly implementation of the
  model (`crates/dittli-engine`) in a Web Worker. On the dev machine it is
  ready about 4x sooner and synthesises about 2x faster than
  onnxruntime-web, and the download shrinks from 16.5 MB to 4.5 MB per
  language. Threads when the page is cross-origin isolated (COOP/COEP),
  else a single-thread build; relaxed SIMD where supported; convolution
  tiles timed once per device. In Node (no Web Workers) it runs on the
  calling thread.
- **Asset layout:** the engine is served from `${assetBase}engine/` (option
  `engineBase`). Language packs ship `model.weights` (int4 engine weights)
  instead of `model.onnx`. `assetBase` is now optional and defaults to
  `/tts/`.
- **`play()` starts at the first run** and schedules later runs
  sample-accurately, so audio is identical to `synthesize()` but long texts
  start sooner.
- **German G2P:** a sentence longer than one run (350 phonemes) is split
  after its last comma, semicolon or colon before falling back to a word gap.
- **`@dittli/tts-en` now ships a new Apache-2.0 model** (credited in NOTICE)
  instead of the VITS model: 4 voices (Eleanor, Edith, Otis, Frank), 24 kHz.
  The JS G2P is a port of the model's training front end (misaki lexicon,
  CMUdict, BART fallback, text normalisation); no espeak.
- **`@dittli/tts-de` now ships the same model family** with 4 voices (Anna,
  Mia, Lukas, Paul). Its German was trained on espeak-ng output; the new
  rule-based G2P (`german.py`, mirrored by `g2p_de.js`) writes the
  same phoneme set (vowel length, stress, schwa, r-variants, prefix /
  compound / suffix splitting) without espeak.
- **`@dittli/tts-de`: titles.** All-caps words are read as words when they
  can be pronounced in German (NASA, DER GROSSE TAG, SUPERPAPAGEI) and
  spelled otherwise (TV, ARD; a short spell list covers ADAC, USA, ...);
  spaced dashes become pauses; "Die drei ???" reads "Fragezeichen"; common
  English words in German titles (Paw, Patrol, Show, Story, ...) get German
  pronunciations.

### Added (licensing)
- NOTICE credits the upstream model, misaki (hexgrad) and the CMU
  Pronouncing Dictionary; all three npm packages ship LICENSE and NOTICE,
  and `check-publish-assets.js` refuses to publish stale copies.

### Removed
- `scripts/gen_metadata.py` and `npm run g2p:metadata`: both npm packs get
  their metadata from `scripts/build_pack.py`.
- `@dittli/tts-core/ort-wasm/` and `copy-ort-wasm.js`: the package no longer
  bundles the 12 MB ORT WebAssembly.
- **VITS support and the `onnxruntime-web` dependency** of `@dittli/tts-core`:
  packs must be `dittli2`. Options `ortAssetBase` and `executionProviders`
  are gone; `verbose` now only logs a failed warm-up.
- **The TinyTTS-derived Python package**: VITS model, training, ONNX export,
  English G2P, symbol table, checkpoints (`G.pth`, `G_de.pth`), `tools/`,
  data/training scripts and their docs. The Python side is now dev tooling
  (German G2P source of truth, tests, pack/engine builds) and is not
  published to PyPI. All of it remains in the git history.

### Added
- **`@dittli/tts-core/vite`:** a Vite plugin that serves the engine and the
  installed language packs at `/tts/` in dev and emits them into the build;
  `isolation: true` also sends COOP/COEP for the threaded engine.
- **`npx dittli-tts-assets <dir>`** copies the same assets for other
  bundlers.
- **`@dittli/tts-core`: `dittli2` model architecture** selected by
  `metadata.architecture`. Voices via the existing
  `speaker` option, listed by `DittliTTS.voices()`.
- **`@dittli/tts-core`: `stream()`** yields each run with its gap as soon as
  it is ready; `runtime()` reports the engine build, threads and isolation;
  `threads` and `engineBase` options.
- **`npm run engine:build` / `engine:test` / `engine:weights`** to rebuild the
  WebAssembly, run the Rust reference test and export engine weights.
  The toolchain is pinned (`rust-toolchain.toml`) and builds are
  reproducible; CI runs the engine tests, rebuilds the WebAssembly and checks
  it matches the committed files, and installs the packed tarballs and
  synthesises English and German. The release workflow runs the same checks
  before publishing.
- **`@dittli/tts-core`: custom pronunciations.** `lexicon` constructor
  option (per language), `setLexicon()`, and a per-call `lexicon`: whole-word,
  case-insensitive text replacements applied before the language pack's G2P.

## [0.6.0] — 2026-06-09

### Fixed
- **`@dittli/tts-en` / `@dittli/tts-de`: acronyms and runs of consecutive
  uppercase letters are now spelled out** (e.g. "NASA", "API", "USB") instead
  of producing near-silent or garbled speech. Initialisms are expanded to their
  spoken letters before phonemisation, in both the JS G2P and the Python
  front-end.
- **`@dittli/tts-core`: stop fetching the 25 MB JSEP WASM at runtime.**
  `src/ort.js` imported the default `onnxruntime-web` entry, whose loader
  hard-references `ort-wasm-simd-threaded.jsep.wasm` (~25 MB, WebGPU build)
  even though we only use the CPU `wasm` provider and only ship the non-jsep
  binary. Switched to the `onnxruntime-web/wasm` subpath, which fetches the
  non-jsep `ort-wasm-simd-threaded.wasm` (~12.4 MB) — the binary
  `copy-ort-wasm.js` already ships — and pulls a smaller JS bundle
  (0.39 MB → 0.07 MB). FP16 model is unaffected (stays 4.6 MB).
- **`@dittli/tts-core`: silence ORT's `[W:onnxruntime:...]` graph-optimisation
  warnings.** They route through `console.error`, so the old `console.warn`
  filter never caught them; raised `ort.env.logLevel` (and the per-session
  `logSeverityLevel`) to `error` instead. Pass `{ verbose: true }` to keep them.

### Changed
- `@dittli/tts-core`: bumped `onnxruntime-web` dependency to `^1.26.0`.
- Docs: renamed `docs/` files to carry their creation date as a prefix,
  renamed `SESSION_NOTES.md` → `docs/HISTORY.md` (now a full project history),
  and added this changelog.

## [0.5.0] — 2026-05-19

### Added
- New public API on `@dittli/tts-core`: `new DittliTTS({ language, assetBase })`,
  `play()`, `synthesize()`, `stop()`, `dispose()`, `loadLanguage()`, and the
  `DittliTTS.preloadWhenIdle()` static factory. Exposes `AudioContextLockedError`
  and `floatToWav()` for power users.
- `.d.ts` type declarations shipped from every package (no more `declare module`
  shim).
- Vitest + happy-dom test suite (`tests/js/`), 58/58 passing.

### Changed
- **Clean-break browser API reshape.** Consumer setup collapses to ~10 lines
  plus a one-time copy of each pack's `assets/` + `ort-wasm/` into the static
  tree.
- Assets relocated to `assets/<lang>/` (renames preserve git history).
- `@dittli/tts-core` is now a `peerDependency` (`^0.5.0`) of the language packs.
- `src/ort.js` is the single `onnxruntime-web` touchpoint.

### Removed
- `static register*`, `modelUrl`/`metadataUrl` constructor options,
  `speak()` returning WAV bytes, and the public `textToPhonemeIds` — no shim.
- Intent to drop the JSEP/WebGPU WASM variant from the publish copy step.
  (Note: the default-entry import still pulled the jsep binary at runtime until
  the Unreleased fix above.)

## [0.4.0] — 2026-05-18

### Changed
- Clean asset layout and consumer ergonomics overhaul.
- Removed module-level `new URL(..., import.meta.url)`, which had blocked
  English under Vite dependency pre-bundling.

_Not published to npm (skipped in favour of the 0.5.0 clean break)._

## [0.2.0] — 2026-04-30

### Added
- Last public npm release prior to the 0.5.0 clean break.

## [0.1.0] — 2026-04-30

### Added
- Split the single package into an npm workspace: `@dittli/tts-core`
  (ONNX inference engine + CLI), `@dittli/tts-en` (English G2P, CMU dict,
  neural fallback), and `@dittli/tts-de` (German rules).
- German language support (Thorsten Voice): symbol-table extension, Python + JS
  G2P (parity-tested), training infrastructure, and ONNX export.
- Repository restructure (TinyTTS → Dittli TTS): `src/` layout, `pyproject.toml`
  + `uv`, Biome + Ruff linting, and a pytest suite.

[Unreleased]: https://github.com/dittlihq/dittli-tts/compare/v0.5.0...HEAD
[0.5.0]: https://github.com/dittlihq/dittli-tts/releases/tag/v0.5.0
[0.4.0]: https://github.com/dittlihq/dittli-tts/compare/v0.2.0...v0.4.0
[0.2.0]: https://github.com/dittlihq/dittli-tts/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/dittlihq/dittli-tts/releases/tag/v0.1.0
