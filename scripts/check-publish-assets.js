#!/usr/bin/env node
const fs = require("node:fs");
const path = require("node:path");

const ORT_WASM_ASSETS = [
  "ort-wasm/ort-wasm-simd-threaded.mjs",
  "ort-wasm/ort-wasm-simd-threaded.wasm",
];

const MANIFEST = {
  "tts-core": [
    "src/index.js",
    "src/index.d.ts",
    "src/internal.js",
    "src/internal.d.ts",
    "src/ort.js",
    "src/audio.js",
    "src/engine.js",
    "src/kitten.js",
    "src/lexicon.js",
    ...ORT_WASM_ASSETS,
  ],
  "tts-en": [
    "src/index.js",
    "src/index.d.ts",
    "src/g2p_en.js",
    "src/misaki_en.js",
    "src/norm_en.js",
    "src/num2words_en.js",
    "src/bart.js",
    "assets/en/metadata.json",
    "assets/en/model.onnx",
    "assets/en/lexicon.json",
    "assets/en/g2p_bart.json",
    "assets/en/g2p_bart.bin",
    "assets/en/voices/eleanor.bin",
    "assets/en/voices/edith.bin",
    "assets/en/voices/otis.bin",
    "assets/en/voices/frank.bin",
  ],
  "tts-de": [
    "src/index.js",
    "src/index.d.ts",
    "src/g2p_de.js",
    "src/norm_de.js",
    "src/g2p_de_rules.json",
    "assets/de/metadata.json",
    "assets/de/model.onnx",
    "assets/de/voices/anna.bin",
    "assets/de/voices/mia.bin",
    "assets/de/voices/lukas.bin",
    "assets/de/voices/paul.bin",
  ],
};

const pkg = process.argv[2];
if (!pkg || !MANIFEST[pkg]) {
  console.error(`Usage: check-publish-assets.js <${Object.keys(MANIFEST).join("|")}>`);
  process.exit(2);
}

const pkgRoot = path.resolve(__dirname, "..", "packages", pkg);
const missing = MANIFEST[pkg].filter((rel) => !fs.existsSync(path.join(pkgRoot, rel)));

if (missing.length) {
  console.error(`[${pkg}] cannot publish — ${missing.length} required file(s) missing:`);
  for (const m of missing) console.error(`  - ${m}`);
  console.error(
    `\nIf a model or voice file is missing, rebuild the pack:\n` +
      `  python scripts/build_kitten_pack.py en packages/tts-en/assets --misaki-data <site-packages>/misaki/data\n` +
      `  python scripts/build_kitten_pack.py de packages/tts-de/assets\n` +
      `\nIf an ORT WASM asset is missing in tts-core, run:\n` +
      `  node packages/tts-core/scripts/copy-ort-wasm.js`,
  );
  process.exit(1);
}

console.log(`[${pkg}] all ${MANIFEST[pkg].length} required files present.`);
