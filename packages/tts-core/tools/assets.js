/**
 * Node-only: finds the files a page needs at `assetBase` — the engine of
 * this package and the `assets/` of every installed @dittli/tts-* language
 * pack — for the Vite plugin (./vite.js) and the copy command (./cli.js).
 */

import { cpSync, existsSync, mkdirSync, readdirSync, statSync } from "node:fs";
import { dirname, join, relative, resolve, sep } from "node:path";
import { fileURLToPath } from "node:url";

const ENGINE_DIR = resolve(dirname(fileURLToPath(import.meta.url)), "..", "engine");

/** `[{ name, from, to }]`: directories to serve, `to` relative to assetBase. */
export function assetDirs(root = process.cwd()) {
  const dirs = [{ name: "@dittli/tts-core", from: ENGINE_DIR, to: "engine" }];
  const scope = join(root, "node_modules", "@dittli");
  if (!existsSync(scope)) return dirs;
  for (const pkg of readdirSync(scope).sort()) {
    const assets = join(scope, pkg, "assets");
    if (pkg === "tts-core" || !existsSync(assets)) continue;
    for (const lang of readdirSync(assets).sort()) {
      if (statSync(join(assets, lang)).isDirectory()) {
        dirs.push({ name: `@dittli/${pkg}`, from: join(assets, lang), to: lang });
      }
    }
  }
  return dirs;
}

/** `Map<path under assetBase, absolute file>` of every file in `assetDirs(root)`. */
export function assetFiles(root = process.cwd()) {
  const files = new Map();
  const walk = (dir, from, to) => {
    for (const entry of readdirSync(dir, { withFileTypes: true })) {
      const abs = join(dir, entry.name);
      if (entry.isDirectory()) walk(abs, from, to);
      else files.set(`${to}/${relative(from, abs).split(sep).join("/")}`, abs);
    }
  };
  for (const { from, to } of assetDirs(root)) walk(from, from, to);
  return files;
}

/** Copies everything to `dest` (e.g. `public/tts`). Returns the copied directories. */
export function copyAssets(dest, root = process.cwd()) {
  const dirs = assetDirs(root);
  mkdirSync(dest, { recursive: true });
  for (const { from, to } of dirs) cpSync(from, join(dest, to), { recursive: true });
  return dirs;
}
