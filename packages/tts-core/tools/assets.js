/**
 * Node-only: finds the files a page needs at `assetBase` — the engine of
 * this package and the `assets/` of every installed @dittli/tts-* language
 * pack — for the Vite plugin (./vite.js) and the copy command (./cli.js).
 */

import { cpSync, existsSync, mkdirSync, readdirSync, statSync } from "node:fs";
import { dirname, join, resolve, sep } from "node:path";
import { fileURLToPath } from "node:url";

const ENGINE_DIR = resolve(dirname(fileURLToPath(import.meta.url)), "..", "engine");

// statSync follows symlinks (npm `file:` deps, pnpm)
const subdirs = (dir) =>
  readdirSync(dir)
    .filter((name) => statSync(join(dir, name)).isDirectory())
    .sort();

/**
 * `{ engine, packs }`, each `{ name, from, to }` with `to` relative to assetBase.
 * Packs are looked up like Node resolves packages: in `root/node_modules`, then
 * each parent's (hoisted workspace installs); the nearest copy of a pack wins.
 */
export function assetDirs(root = process.cwd()) {
  const engine = { name: "@dittli/tts-core", from: ENGINE_DIR, to: "engine" };
  const found = new Map();
  for (let dir = resolve(root); ; dir = dirname(dir)) {
    const scope = join(dir, "node_modules", "@dittli");
    if (existsSync(scope)) {
      for (const pkg of subdirs(scope)) {
        const assets = join(scope, pkg, "assets");
        if (pkg === "tts-core" || found.has(pkg) || !existsSync(assets)) continue;
        found.set(pkg, assets);
      }
    }
    if (dirname(dir) === dir) break;
  }
  const packs = [...found]
    .sort(([a], [b]) => a.localeCompare(b))
    .flatMap(([pkg, assets]) =>
      subdirs(assets).map((lang) => ({
        name: `@dittli/${pkg}`,
        from: join(assets, lang),
        to: lang,
      })),
    );
  return { engine, packs };
}

/** `Map<path under assetBase, absolute file>` of every file in `assetDirs(root)`. */
export function assetFiles(root = process.cwd()) {
  const { engine, packs } = assetDirs(root);
  const files = new Map();
  for (const { from, to } of [engine, ...packs]) {
    for (const rel of readdirSync(from, { recursive: true })) {
      const abs = join(from, rel);
      if (statSync(abs).isFile()) files.set(`${to}/${rel.split(sep).join("/")}`, abs);
    }
  }
  return files;
}

/** Copies everything to `dest` (e.g. `public/tts`). Returns `assetDirs(root)`. */
export function copyAssets(dest, root = process.cwd()) {
  const dirs = assetDirs(root);
  mkdirSync(dest, { recursive: true });
  for (const { from, to } of [dirs.engine, ...dirs.packs]) {
    cpSync(from, join(dest, to), { recursive: true });
  }
  return dirs;
}
