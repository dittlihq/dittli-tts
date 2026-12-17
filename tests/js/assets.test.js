// @vitest-environment node
/** Asset discovery behind the Vite plugin and `dittli-tts-assets`. */

import { mkdirSync, mkdtempSync, readdirSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, describe, expect, it } from "vitest";
import { assetFiles, copyAssets } from "../../packages/tts-core/tools/assets.js";

const roots = [];

function project(packs) {
  const root = mkdtempSync(join(tmpdir(), "dittli-assets-"));
  roots.push(root);
  for (const [pkg, files] of Object.entries(packs)) {
    for (const [rel, body] of Object.entries(files)) {
      const file = join(root, "node_modules", "@dittli", pkg, rel);
      mkdirSync(join(file, ".."), { recursive: true });
      writeFileSync(file, body);
    }
  }
  return root;
}

afterEach(() => {
  for (const r of roots.splice(0)) rmSync(r, { recursive: true, force: true });
});

describe("assetFiles", () => {
  it("lists the engine and each installed pack's assets under assetBase paths", () => {
    const root = project({
      "tts-de": { "assets/de/metadata.json": "{}", "assets/de/voices/anna.bin": "x" },
      "tts-xx": { "src/index.js": "" },
    });
    const files = [...assetFiles(root).keys()];
    expect(files).toContain("engine/dittli.wasm");
    expect(files).toContain("engine/worker.js");
    expect(files).toContain("de/metadata.json");
    expect(files).toContain("de/voices/anna.bin");
    expect(files.some((f) => f.startsWith("xx/"))).toBe(false);
  });

  it("finds packs hoisted to a parent node_modules", () => {
    const root = project({ "tts-en": { "assets/en/metadata.json": "{}" } });
    const app = join(root, "apps", "web");
    mkdirSync(app, { recursive: true });
    expect([...assetFiles(app).keys()]).toContain("en/metadata.json");
  });

  it("finds only the engine without packs", () => {
    const root = project({});
    expect([...assetFiles(root).keys()].every((f) => f.startsWith("engine/"))).toBe(true);
  });
});

describe("copyAssets", () => {
  it("copies into one tree", () => {
    const root = project({ "tts-en": { "assets/en/metadata.json": "{}" } });
    const dest = join(root, "public", "tts");
    copyAssets(dest, root);
    expect(readdirSync(dest).sort()).toEqual(["en", "engine"]);
  });
});
