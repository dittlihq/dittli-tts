import { defineConfig } from "vite";

// Cross-origin isolation lets the engine use threads. Without these headers
// it runs on one thread, which works too.
const isolation = {
  "Cross-Origin-Opener-Policy": "same-origin",
  "Cross-Origin-Embedder-Policy": "require-corp",
};

export default defineConfig({
  // The smoke app keeps a vanilla Vite config — the only setup is the
  // pre-build `copy-assets.mjs` step that copies per-language assets
  // and the engine files into public/tts/. That's the same one-shot
  // copy a real consumer does.
  server: {
    fs: { strict: false },
    headers: isolation,
  },
  preview: { headers: isolation },
  optimizeDeps: {
    // Skip dep pre-bundling for the workspace packages — they're already
    // ESM and Vite would otherwise yank them out of the workspace tree
    // and break the sibling `assets/` lookup.
    exclude: ["@dittli/tts-core", "@dittli/tts-en", "@dittli/tts-de"],
  },
});
