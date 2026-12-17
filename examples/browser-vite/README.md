# browser-vite example

The smallest Vite setup for `@dittli/tts-*`, using the packages in this
repository.

```bash
cd examples/browser-vite
npm install
npm run dev        # or: npm run build && npm run preview
```

Open http://localhost:5173/, pick a language, hit **Play**.

## What it shows

- `vite.config.js`: one plugin, `dittliTTS({ isolation: true })` from
  `@dittli/tts-core/vite`. It serves the engine and the installed language
  packs' assets at `/tts/` and writes them into `dist/tts/`; `isolation`
  sends the COOP/COEP headers that let the engine use threads.
- `src/main.js`: `new DittliTTS({ language })`, `init()`, `play()`,
  `stop()`, `onProgress`, and `runtime()` to show the build in use.

In an app outside this repository, depend on the published versions
instead of `file:` paths.
