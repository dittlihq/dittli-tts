#!/usr/bin/env node
const fs = require("node:fs");
const path = require("node:path");

const MANIFEST = {
  "tts-core": [
    "src/index.js",
    "src/index.d.ts",
    "src/internal.js",
    "src/internal.d.ts",
    "src/audio.js",
    "src/engine.js",
    "src/model.js",
    "src/lexicon.js",
    "src/runner.js",
    "engine/worker.js",
    "engine/dittli.wasm",
    "engine/dittli-relaxed.wasm",
    "engine/dittli-mt.wasm",
    "engine/dittli-mt-relaxed.wasm",
    "engine/core.js",
    "tools/assets.js",
    "tools/cli.js",
    "tools/vite.js",
    "tools/vite.d.ts",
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
    "assets/en/model.weights",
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
    "assets/de/model.weights",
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
      `  python scripts/build_pack.py en packages/tts-en/assets --misaki-data <site-packages>/misaki/data\n` +
      `  python scripts/build_pack.py de packages/tts-de/assets\n` +
      `\nIf an engine file is missing in tts-core, run: npm run engine:build`,
  );
  process.exit(1);
}

// Apache-2.0 (ours and the upstream projects') and CMUdict's terms travel with each package.
for (const f of ["LICENSE", "NOTICE"]) {
  const root = fs.readFileSync(path.resolve(__dirname, "..", f), "utf8");
  const own = path.join(pkgRoot, f);
  if (!fs.existsSync(own) || fs.readFileSync(own, "utf8") !== root) {
    console.error(`[${pkg}] ${f} is missing or differs from the repository's; copy it:`);
    console.error(`  cp ${f} packages/${pkg}/${f}`);
    process.exit(1);
  }
}

console.log(
  `[${pkg}] all ${MANIFEST[pkg].length} required files present, LICENSE and NOTICE current.`,
);
