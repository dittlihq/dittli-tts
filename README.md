<p align="center">
  <img src="dittli_tts.jpg" alt="Dittli TTS" width="480"/>
</p>

<h1 align="center">Dittli TTS</h1>

<p align="center">
  Browser-first lightweight text-to-speech — forked from <a href="https://github.com/tronghieuit/tiny-tts">TinyTTS</a> by tronghieuit
</p>

---

Speech synthesis computed in the browser: Kitten TTS 2 Pico (KittenML, Apache-2.0) on a
dependency-free Rust/WebAssembly engine, 4.3 MB of int4 weights per language, 24 kHz, CPU only.

Version 2 replaces the TinyTTS-derived VITS model, its Python training stack and the
onnxruntime-web runtime; they remain in the git history.

## Languages (npm)

| Language | Package | Voices | Whisper WER, held-out sentences |
|---|---|---|---|
| English | `@dittli/tts-en` | Eleanor, Edith, Otis, Frank | 1.4 % (50 sentences) |
| German | `@dittli/tts-de` | Anna, Mia, Lukas, Paul | 4.5 % (100 sentences) |

---

## Browser (npm)

The npm packages are browser ESM (they also run in Node, on the calling thread).
`@dittli/tts-core` is the runtime; install it alongside a language pack:

```bash
npm install @dittli/tts-core @dittli/tts-en           # English
npm install @dittli/tts-core @dittli/tts-de           # German
npm install @dittli/tts-core @dittli/tts-en @dittli/tts-de  # both
```

```js
import { DittliTTS } from "@dittli/tts-core";
import "@dittli/tts-en";  // side-effect register

const tts = new DittliTTS({ language: "en", assetBase: "/tts/" });
await tts.play("Hello, world!", { speaker: "Eleanor" });
```

`play()` owns the AudioContext and stop/cancellation. It starts at the first
run (one or a few sentences, at most 350 phonemes) and schedules each later
run on the exact sample where the previous one ends plus the usual pause,
so long texts start quickly and sound the same as one buffer. For raw
samples call `synthesize()`, which returns `{ samples: Float32Array,
sampleRate: number }`, or iterate `stream()` to get the runs as they are
ready.

The engine runs in a Web Worker, so synthesis never blocks the page. It uses
threads (default `min(4, cores - 1)`, option `threads`) when the page is
cross-origin isolated, i.e. served with

```
Cross-Origin-Opener-Policy: same-origin
Cross-Origin-Embedder-Policy: require-corp
```

and otherwise runs single-threaded; it also picks a fused multiply-add build
where the browser supports relaxed SIMD. `tts.runtime()` says which build
runs. On first use per device, `init()` times the engine's kernel variants
once and remembers the fastest (localStorage).

### Setup: copy the assets

`assetBase` is a URL prefix that points at where the language assets live;
the engine files are looked up at `${assetBase}engine/` (option
`engineBase`). The library never loads assets via `import.meta.url`, so it
works under Vite dep pre-bundling, Webpack 5, Rollup, and esbuild without
any extra plugins.

Copy these directories into your static asset tree once
(typically `public/tts/`):

| From                                            | To                   |
| ----------------------------------------------- | -------------------- |
| `node_modules/@dittli/tts-en/assets/en/`        | `public/tts/en/`     |
| `node_modules/@dittli/tts-de/assets/de/`        | `public/tts/de/`     |
| `node_modules/@dittli/tts-core/engine/`         | `public/tts/engine/` |

A `postinstall` script or a Vite static-copy plugin works. See
[`examples/browser-vite/copy-assets.mjs`](./examples/browser-vite/copy-assets.mjs)
for a 20-line reference implementation.

### Idle preload, cancellation, multi-language

```js
import { DittliTTS } from "@dittli/tts-core";
import "@dittli/tts-en";
import "@dittli/tts-de";

// Construct + init + warm via requestIdleCallback.
const tts = await DittliTTS.preloadWhenIdle({
  language: "en",
  assetBase: "/tts/",
});

// Add a second language to the same instance.
await tts.loadLanguage("de");

// Cancellable playback (e.g. cancel the previous utterance on click).
const controller = new AbortController();
await tts.play("Guten Morgen", { language: "de", signal: controller.signal });

// Stop any current playback without disposing the engine.
tts.stop();
```

### Custom pronunciations

For names, brands and English words in German text (audiobook titles, for
example), pass replacements written in the language's own spelling. Keys
match whole words or phrases, ignoring case; longer keys win.

```js
const tts = new DittliTTS({
  language: "de",
  assetBase: "/tts/",
  lexicon: { de: { PAW: "Pa", Jason: "Dschäjsen" } },
});
tts.setLexicon("de", { PAW: "Pa" });              // replace a language's entries
await tts.play("Folge 3", { lexicon: { Folge: "Episode" } }); // per call
```

The German pack also reads all-caps words as words when they can be
pronounced (NASA, DER GROSSE TAG) and spells the rest (TV, ARD); a spaced
dash becomes a short pause, like brackets.

## Repository layout

```
crates/
  kitten-engine/        Rust engine for Kitten TTS 2 Pico -> packages/tts-core/engine/
packages/               npm workspace — three published packages
  tts-core/             @dittli/tts-core   runtime: Pico engine (wasm + worker), playback
  tts-en/               @dittli/tts-en     English: Kitten TTS 2 Pico + JS G2P
  tts-de/               @dittli/tts-de     German: Kitten TTS 2 Pico + JS G2P
src/dittli_tts/text/    German G2P in Python, source of truth for packages/tts-de
scripts/
  build_kitten_pack.py  builds a language pack's assets from Kitten TTS 2 Pico
  export_kitten_engine.py  int4 engine weights from the upstream safetensors
  dump_kitten_reference.py reference tensors for the engine's Rust test
  gen_de_rules.py       regenerates German G2P rules JSON from the Python source
  test-publish.sh       packs, installs and runs the tarballs in a scratch project
examples/browser-vite/  minimal Vite app with the COOP/COEP headers
tests/                  vitest (tests/js), pytest (unit + G2P parity)
docs/                   plan and history notes
```

---

## Building the assets

The npm packs run Kitten TTS 2 Pico (Apache-2.0). Their assets (int4
engine weights, fp16 voice tables, metadata) are built from the upstream
release:

```bash
uv run python scripts/build_kitten_pack.py en packages/tts-en/assets --misaki-data <site-packages>/misaki/data
uv run python scripts/build_kitten_pack.py de packages/tts-de/assets
```

The engine (`crates/kitten-engine`) is committed as four WebAssembly builds
in `packages/tts-core/engine/` (single-thread, relaxed SIMD, threaded, both).
After changing the Rust code, rebuild them and run the reference test:

```bash
rustup target add wasm32-unknown-unknown && rustup component add rust-src
npm run engine:build
npm run engine:test   # set KITTEN_WEIGHTS / KITTEN_REF_DIR for the reference comparison
```

The German G2P tables are generated from the Python source of truth:

```
src/dittli_tts/text/german_kitten.py
         │
         ▼  npm run g2p:gen
         │  (python scripts/gen_de_rules.py)
         │
packages/tts-de/src/g2p_de_rules.json     ← generated
```

**If you change German G2P rules, run `npm run g2p:gen`** and then the
parity test (`tests/parity/test_g2p_de_parity.py`). The JSON is committed:
it is generated but cheap to regenerate and useful to diff.

---

## Development

Prerequisites: Node.js ≥ 18, Python ≥ 3.10 with [uv](https://github.com/astral-sh/uv),
and a Rust toolchain for engine work.

```bash
git clone https://github.com/dittlihq/dittli-tts.git
cd dittli-tts
uv sync        # pytest, ruff, numpy
npm install    # links @dittli/tts-core, -en, -de as a workspace
```

```bash
npm test                 # pytest (unit + G2P parity) and vitest
npm run test:js          # vitest only
npm run engine:test      # Rust engine
npm run test:publish     # pack, install and run the tarballs
npm run lint             # biome (JS) + ruff (Python)
npm run lint:fix
```

---

## License

Dittli TTS additions © 2026 Dittli TTS contributors, [Apache 2.0](./LICENSE).

Original TinyTTS © 2025 tronghieuit, Apache 2.0. See [NOTICE](./NOTICE).

The npm language packs ship Kitten TTS 2 Pico by KittenML (Apache 2.0); the English pack also
includes misaki lexicons by hexgrad (Apache 2.0) and pronunciations derived from the CMU
Pronouncing Dictionary (BSD-style). Each npm package carries LICENSE and NOTICE.
