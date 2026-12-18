// @vitest-environment node
/** The Vite plugin's dev middleware. */

import { PassThrough } from "node:stream";
import { describe, expect, it } from "vitest";
import dittliTTS from "../../packages/tts-core/tools/vite.js";

function devServer(base, options) {
  const plugin = dittliTTS(options);
  plugin.configResolved({ root: process.cwd(), base });
  let serve;
  plugin.configureServer({ middlewares: { use: (fn) => (serve = fn) } });
  return (url) =>
    new Promise((resolve) => {
      const res = new PassThrough();
      res.headers = {};
      res.setHeader = (k, v) => (res.headers[k.toLowerCase()] = v);
      res.end = () => resolve({ status: res.statusCode ?? 200, headers: res.headers });
      res.on("finish", () => resolve({ status: 200, headers: res.headers }));
      res.resume();
      serve({ url, headers: {} }, res, () => resolve({ status: "next" }));
    });
}

describe("dittliTTS dev middleware", () => {
  it.each([
    ["/", "/tts/engine/worker.js"],
    ["./", "/tts/engine/worker.js"],
    ["", "/tts/engine/worker.js"],
    ["/app", "/app/tts/engine/worker.js"],
    ["https://cdn.example.com/app/", "/app/tts/engine/worker.js"],
  ])("base %j serves %s", async (base, url) => {
    const r = await devServer(base)(url);
    expect(r.status).toBe(200);
    expect(r.headers["content-type"]).toBe("text/javascript");
  });

  it("passes other requests on and sends COOP/COEP with isolation", async () => {
    const get = devServer("/", { isolation: true });
    expect((await get("/src/main.js")).status).toBe("next");
    const r = await get("/tts/engine/dittli.wasm");
    expect(r.headers["cross-origin-embedder-policy"]).toBe("require-corp");
    expect(r.headers["content-type"]).toBe("application/wasm");
  });
});
