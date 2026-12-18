# @dittli/tts-de

German language pack for `@dittli/tts-core`: model weights, 4 voices (Anna, Mia,
Lukas, Paul), 24 kHz, and a rule-based German G2P that also reads all-caps titles
and common English words in German text. No espeak.

```bash
npm install @dittli/tts-core @dittli/tts-de
```

2.0 release candidates are on the `next` tag: add `@next` to each package.

```js
// vite.config.js
import dittliTTS from "@dittli/tts-core/vite";
export default { plugins: [dittliTTS({ isolation: true })] };
```

```js
import { DittliTTS } from "@dittli/tts-core";
import "@dittli/tts-de";

const tts = new DittliTTS({ language: "de" });
button.onclick = () => tts.play("Guten Morgen.");
```

Without Vite, copy the files with `npx dittli-tts-assets public/tts`.
Docs, options and licensing: https://github.com/dittlihq/dittli-tts#readme
