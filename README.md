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

Dittli TTS extends the original TinyTTS with German language support, a full adversarial training
pipeline (Python), and a browser runtime.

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

### VITS models (custom packs)

Packs whose metadata says `"architecture": "vits"` (models exported by the
Python package) still run on onnxruntime-web, which is loaded only when such
a pack is. Serve `ort-wasm-simd-threaded.{mjs,wasm}` from
`node_modules/onnxruntime-web/dist/` at `ortAssetBase` (default
`${assetBase}ort/`). `verbose: true` keeps ORT's warnings, which are
suppressed by default.

For Python / Node-side inference, use the Python package below.

## Python

```bash
pip install dittli-tts
```

```python
from dittli_tts import DittliTTS

tts = DittliTTS(checkpoint_path='checkpoints/G.pth')
tts.speak('Hello, world!', output_path='hello.wav')
```

German inference (requires a trained German checkpoint):

```bash
python -m dittli_tts.inference.engine \
    --lang DE --checkpoint checkpoints_de/G.pth \
    --text "Guten Morgen, wie geht es dir?"
```

## Training

See [docs/2026-04-28_TRAINING_DE.md](docs/2026-04-28_TRAINING_DE.md) for the full cloud training guide (Modal, Kaggle, Vast.ai).

**German fine-tune from the English checkpoint:**

```bash
bash scripts/setup_de_data.sh
python -m dittli_tts.data.preprocess \
    --metadata data/thorsten/metadata.csv \
    --wavs-dir data/thorsten/wavs
python scripts/finetune_de.py \
    --metadata data/thorsten/metadata.csv \
    --wavs-dir data/thorsten/wavs \
    --english-ckpt checkpoints/G.pth \
    --ckpt-dir checkpoints_de/
```

**English from scratch:**

```bash
bash scripts/setup_en_data.sh
python -m dittli_tts.data.preprocess \
    --metadata data/ljspeech/metadata.csv \
    --wavs-dir data/ljspeech/wavs \
    --language EN
python scripts/train_en.py \
    --metadata data/ljspeech/metadata.csv \
    --wavs-dir data/ljspeech/wavs \
    --ckpt-dir checkpoints_en/
```

---

## Repository layout

```
crates/
  kitten-engine/        Rust engine for Kitten TTS 2 Pico -> packages/tts-core/engine/
packages/               npm workspace — three published packages
  tts-core/             @dittli/tts-core   runtime: Pico engine (wasm + worker), playback
  tts-en/               @dittli/tts-en     English: Kitten TTS 2 Pico + JS G2P
  tts-de/               @dittli/tts-de     German: Kitten TTS 2 Pico + JS G2P
src/
  dittli_tts/           Python package (training + Python inference)
    inference/          ONNX export, engine
    training/           trainer, losses, Modal cloud runner
    data/               dataset loader, preprocessor
    text/               G2P (English + German, german_kitten for the npm pack), symbol table
    utils/              config, train config, checkpoint tools
scripts/
  build_kitten_pack.py  builds a language pack's assets from Kitten TTS 2 Pico
  gen_de_rules.py       regenerates German G2P rules JSON from Python source
  finetune_de.py        German fine-tuning entry point
  train_en.py           English from-scratch training entry point
  setup_de_data.sh      downloads Thorsten Voice dataset
  setup_en_data.sh      downloads LJSpeech dataset
checkpoints/
  G.pth                 English checkpoint (committed, ~17 MB)
  symbols_v1_en.txt     symbol snapshot used by the German embedding remapper
docs/                   training guides, session notes
```

---

## Architecture: Python as source of truth

The npm packs run Kitten TTS 2 Pico (Apache-2.0). Their assets (int4
engine weights, fp16 voice tables, metadata) are built from the upstream
release:

```bash
python scripts/build_kitten_pack.py en packages/tts-en/assets --misaki-data <site-packages>/misaki/data
python scripts/build_kitten_pack.py de packages/tts-de/assets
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

`src/dittli_tts/text/german.py` is the separate G2P used for VITS training
in Python.

---

## Onboarding

### Prerequisites

- Node.js ≥ 18, npm ≥ 7
- Python ≥ 3.10, [uv](https://github.com/astral-sh/uv)
- GPU optional (CPU works for inference; GPU needed for training)

### Dev setup

```bash
git clone https://github.com/dittlihq/dittli-tts.git
cd dittli-tts

# Python env
uv sync

# Node.js workspace (links all three packages together)
npm install
```

`npm install` at the root links `@dittli/tts-core`, `@dittli/tts-en`, and `@dittli/tts-de` via the workspace symlinks, so you can `require('@dittli/tts-en')` immediately without publishing.

### Running tests

```bash
npm run test:unit        # Python unit tests (pytest tests/unit)
npm run test:parity      # JS/Python G2P parity tests
npm run test:integration # end-to-end inference tests
```

### Linting

```bash
npm run lint             # biome (JS) + ruff (Python)
npm run lint:fix         # auto-fix where possible
```

### Adding a new language

1. Add G2P logic in `src/dittli_tts/text/<lang>.py` and extend `symbols.py` with any new phonemes.
2. Add the language to `language_id_map` and `language_tone_start_map` in `symbols.py`.
3. Create `packages/tts-<lang>/` following the structure of `tts-en` or `tts-de`.
4. Port the G2P logic to JavaScript (`src/g2p_<lang>.js`).
5. Register it in `packages/tts-<lang>/src/index.js` via `DittliTTS.registerLanguage()`.

### Exporting an ONNX model

After training a new checkpoint:

```bash
python -m dittli_tts.inference.export \
    --checkpoint checkpoints/G.pth \
    --out models/dittli-en.onnx \
    --lang EN
```

Place the resulting `.onnx` next to its sidecar JSON when distributing or testing locally.

---

## License

Dittli TTS additions © 2026 Dittli TTS contributors, [Apache 2.0](./LICENSE).

Original TinyTTS © 2025 tronghieuit, Apache 2.0. See [NOTICE](./NOTICE).

The npm language packs ship Kitten TTS 2 Pico by KittenML (Apache 2.0); the English pack also
includes misaki lexicons by hexgrad (Apache 2.0) and pronunciations derived from the CMU
Pronouncing Dictionary (BSD-style). Each npm package carries LICENSE and NOTICE.
