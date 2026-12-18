/**
 * Vite plugin: serves the engine and the installed language packs' assets
 * at `${base}tts/` in dev and preview, and copies them into the build.
 *
 *   import dittliTTS from "@dittli/tts-core/vite";
 *   export default { plugins: [dittliTTS()] };
 */

import { createReadStream, statSync } from "node:fs";
import { join, resolve } from "node:path";
import { assetFiles, copyAssets } from "./assets.js";

const TYPES = {
  wasm: "application/wasm",
  js: "text/javascript",
  json: "application/json",
};

const ISOLATION = {
  "Cross-Origin-Opener-Policy": "same-origin",
  "Cross-Origin-Embedder-Policy": "require-corp",
};

/** URL path the dev and preview servers use for `base` ("./" and "" serve at "/", a full URL at its path). */
function servedBase(base) {
  let path = "/";
  if (base.startsWith("/")) path = base;
  else if (URL.canParse(base)) path = new URL(base).pathname;
  return path.replace(/\/?$/, "/");
}

/**
 * @param {object} [o]
 * @param {string} [o.dir]  directory under Vite's `base`, default "tts" (the library's default assetBase)
 * @param {boolean} [o.isolation]  send COOP/COEP from the dev and preview servers so the engine can use threads
 */
export default function dittliTTS({ dir = "tts", isolation = false } = {}) {
  let root;
  let files;
  let prefix;

  // Revalidated by mtime so a reload doesn't download the model again.
  const serve = (req, res, next) => {
    const path = decodeURIComponent((req.url || "").split("?")[0]);
    const file = path.startsWith(prefix) ? files.get(path.slice(prefix.length)) : undefined;
    if (!file) return next();
    // server.headers only reaches Vite's own responses; the worker script needs COEP too.
    if (isolation) for (const [k, v] of Object.entries(ISOLATION)) res.setHeader(k, v);
    const { size, mtime } = statSync(file);
    const modified = mtime.toUTCString();
    res.setHeader("Cache-Control", "no-cache");
    res.setHeader("Last-Modified", modified);
    if (req.headers["if-modified-since"] === modified) {
      res.statusCode = 304;
      return res.end();
    }
    res.setHeader("Content-Type", TYPES[file.split(".").pop()] || "application/octet-stream");
    res.setHeader("Content-Length", size);
    createReadStream(file).pipe(res);
  };

  return {
    name: "dittli-tts",
    config: () =>
      isolation ? { server: { headers: ISOLATION }, preview: { headers: ISOLATION } } : undefined,
    configResolved(config) {
      root = config.root;
      files = assetFiles(root);
      prefix = `${servedBase(config.base)}${dir}/`;
    },
    configureServer(server) {
      server.middlewares.use(serve);
    },
    writeBundle(options) {
      copyAssets(join(resolve(root, options.dir), dir), root);
    },
  };
}
