#!/usr/bin/env node
// Copies the engine and every installed language pack's assets to a static directory:
//   npx dittli-tts-assets public/tts
import { resolve } from "node:path";
import { copyAssets } from "./assets.js";

const dest = process.argv[2];
if (!dest || dest.startsWith("-")) {
  console.error("usage: dittli-tts-assets <dest-dir>   e.g. dittli-tts-assets public/tts");
  process.exit(2);
}
const { engine, packs } = copyAssets(resolve(dest));
for (const d of [engine, ...packs]) console.log(`${d.name}: ${d.to}/ -> ${dest}/${d.to}/`);
if (!packs.length)
  console.warn("no language pack found: npm install @dittli/tts-en or @dittli/tts-de");
