/**
 * Vite plugin: serves the engine and the installed language packs' assets
 * at `${base}tts/` in dev and preview, and writes them into the build.
 *
 *   import dittliTTS from "@dittli/tts-core/vite";
 *   export default { plugins: [dittliTTS()] };
 */

import { createReadStream, readFileSync } from "node:fs";
import { assetFiles } from "./assets.js";

const TYPES = {
  wasm: "application/wasm",
  js: "text/javascript",
  json: "application/json",
};

const ISOLATION = {
  "Cross-Origin-Opener-Policy": "same-origin",
  "Cross-Origin-Embedder-Policy": "require-corp",
};

/**
 * @param {object} [o]
 * @param {string} [o.dir]  directory under Vite's `base`, default "tts" (the library's default assetBase)
 * @param {boolean} [o.isolation]  send COOP/COEP from the dev and preview servers so the engine can use threads
 */
export default function dittliTTS({ dir = "tts", isolation = false } = {}) {
  let files;
  let prefix;

  const middleware = (req, res, next) => {
    if (isolation) for (const [k, v] of Object.entries(ISOLATION)) res.setHeader(k, v);
    const path = decodeURIComponent((req.url || "").split("?")[0]);
    const file = path.startsWith(prefix) ? files.get(path.slice(prefix.length)) : undefined;
    if (!file) return next();
    res.setHeader("Content-Type", TYPES[file.split(".").pop()] || "application/octet-stream");
    createReadStream(file).pipe(res);
  };

  return {
    name: "dittli-tts",
    configResolved(config) {
      files = assetFiles(config.root);
      prefix = `${config.base.replace(/\/?$/, "/")}${dir}/`;
    },
    configureServer(server) {
      server.middlewares.use(middleware);
    },
    configurePreviewServer(server) {
      if (isolation) {
        server.middlewares.use((_req, res, next) => {
          for (const [k, v] of Object.entries(ISOLATION)) res.setHeader(k, v);
          next();
        });
      }
    },
    generateBundle() {
      for (const [rel, file] of files) {
        this.emitFile({ type: "asset", fileName: `${dir}/${rel}`, source: readFileSync(file) });
      }
    },
  };
}
