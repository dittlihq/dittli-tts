<p align="center">
  <img src="dittli_tts.jpg" alt="Dittli TTS" width="480"/>
</p>

<h1 align="center">Dittli TTS</h1>

<p align="center">
  Browser-first lightweight text-to-speech — forked from <a href="https://github.com/tronghieuit/tiny-tts">TinyTTS</a> by tronghieuit
</p>

---

Speech synthesis computed in the browser: a small Apache-2.0 TTS model (see [License](#license)) on a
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

2.0 is in release candidates on the npm `next` tag; until 2.0.0 is out, add
`@next` to each package (`npm install @dittli/tts-core@next @dittli/tts-en@next`).

```bash
npm install @dittli/tts-core @dittli/tts-en           # English
npm install @dittli/tts-core @dittli/tts-de           # German
npm install @dittli/tts-core @dittli/tts-en @dittli/tts-de  # both
```

With Vite, add the plugin; it serves the engine and the installed packs'
files at `/tts/` and copies them into the build:

```js
// vite.config.js
import dittliTTS from "@dittli/tts-core/vite";
export default { plugins: [dittliTTS()] };
```

```js
import { DittliTTS } from "@dittli/tts-core";
import "@dittli/tts-en";  // registers the English pack

const tts = new DittliTTS({ language: "en" });
await tts.play("Hello, world!", { speaker: "Eleanor" });
```

`play()` owns the AudioContext and stop/cancellation. It starts at the first
run (one or a few sentences, at most 350 phonemes) and schedules each later
run on the exact sample where the previous one ends plus the usual pause,
so long texts start quickly and sound the same as one buffer. For raw
samples call `synthesize()`, which returns `{ samples: Float32Array,
sampleRate: number }`, or iterate `stream()` to get the runs as they are
ready. Browsers only start audio after a user gesture, so call `play()`
from a click handler (otherwise it throws `AudioContextLockedError`).

### Other bundlers

Copy the files once, e.g. in `postinstall` or before the build:

```bash
npx dittli-tts-assets public/tts
```

That writes `public/tts/engine/` and one folder per installed language pack
(`public/tts/en/`, `public/tts/de/`). Serve them anywhere and pass that URL
as `assetBase` (default `"/tts/"`; the engine is looked up at
`${assetBase}engine/`, option `engineBase`). The library never loads assets
via `import.meta.url`, so bundlers need no special handling.

### Threads

The engine runs in a Web Worker, so synthesis never blocks the page. It
uses threads (default `min(4, cores - 1)`, option `threads`) when the page
is cross-origin isolated, i.e. served with

```
Cross-Origin-Opener-Policy: same-origin
Cross-Origin-Embedder-Policy: require-corp
```

and otherwise runs single-threaded, about half as fast; nothing else
changes. `dittliTTS({ isolation: true })` sends these headers from Vite's
dev and preview servers; in production your server has to. Note that
`require-corp` blocks cross-origin embeds (iframes, images, scripts) that
do not opt in. The engine also picks a fused multiply-add build where the
browser supports relaxed SIMD; `tts.runtime()` says which build runs. On
first use per device, `init()` times the engine's kernel variants once and
remembers the fastest (localStorage).

### Idle preload, cancellation, multi-language

```js
import { DittliTTS } from "@dittli/tts-core";
import "@dittli/tts-en";
import "@dittli/tts-de";

// Construct + init + warm via requestIdleCallback.
const tts = await DittliTTS.preloadWhenIdle({ language: "en" });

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
  dittli-engine/        Rust inference engine -> packages/tts-core/engine/
packages/               npm workspace — three published packages
  tts-core/             @dittli/tts-core   runtime: engine (wasm + worker), playback
  tts-en/               @dittli/tts-en     English: model + JS G2P
  tts-de/               @dittli/tts-de     German: model + JS G2P
src/dittli_tts/text/    German G2P in Python, source of truth for packages/tts-de
scripts/
  build_pack.py  builds a language pack's assets from the upstream model
  export_engine_weights.py  int4 engine weights from the upstream safetensors
  dump_engine_reference.py reference tensors for the engine's Rust test
  gen_de_rules.py       regenerates German G2P rules JSON from the Python source
  test-publish.sh       packs, installs and runs the tarballs in a scratch project
examples/browser-vite/  minimal Vite app (plugin, threads)
tests/                  vitest (tests/js), pytest (unit + G2P parity)
docs/                   project history
```

---

## Building the assets

The npm packs run an Apache-2.0 model (see [License](#license)). Their assets (int4
engine weights, fp16 voice tables, metadata) are built from the upstream
release:

```bash
uv run python scripts/build_pack.py en packages/tts-en/assets --misaki-data <site-packages>/misaki/data
uv run python scripts/build_pack.py de packages/tts-de/assets
```

The engine (`crates/dittli-engine`) is committed as four WebAssembly builds
in `packages/tts-core/engine/` (single-thread, relaxed SIMD, threaded, both).
After changing the Rust code, rebuild them and run the reference test.
`rust-toolchain.toml` pins the toolchain and the build remaps local paths, so
the output is reproducible; CI rebuilds and fails if the committed files
differ.

```bash
rustup toolchain install   # toolchain, rust-src and wasm32 target from rust-toolchain.toml
npm run engine:build
npm run engine:test   # set ENGINE_WEIGHTS / ENGINE_REF_DIR for the reference comparison
```

The German G2P tables are generated from the Python source of truth:

```
src/dittli_tts/text/german.py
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
