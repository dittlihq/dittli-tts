# @dittli/tts-en

English language pack for `@dittli/tts-core`: model weights, 4 voices (Eleanor,
Edith, Otis, Frank), 24 kHz, and an English G2P (lexicon, CMUdict, small neural
fallback for unknown words). No espeak.

```bash
npm install @dittli/tts-core @dittli/tts-en
```

2.0 release candidates are on the `next` tag: add `@next` to each package.

```js
// vite.config.js
import dittliTTS from "@dittli/tts-core/vite";
export default { plugins: [dittliTTS({ isolation: true })] };
```

```js
import { DittliTTS } from "@dittli/tts-core";
import "@dittli/tts-en";

const tts = new DittliTTS({ language: "en" });
button.onclick = () => tts.play("Hello there.");
```

Without Vite, copy the files with `npx dittli-tts-assets public/tts`.
Docs, options and licensing: https://github.com/dittlihq/dittli-tts#readme
