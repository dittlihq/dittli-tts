/**
 * Reads a JSON array of strings from stdin, prints { input: phonemes } JSON to
 * stdout (with the argument `chunks`: { input: [run, ...] }). Used by tests/parity/test_g2p_de_parity.py — not a public entry point.
 *
 * Requires Node >= 22 for JSON modules with import attributes.
 */
import { chunks, phonemize } from "../packages/tts-de/src/g2p_de.js";

let buf = "";
process.stdin.setEncoding("utf-8");
process.stdin.on("data", (chunk) => {
  buf += chunk;
});
process.stdin.on("end", () => {
  const fn = process.argv[2] === "chunks" ? chunks : phonemize;
  const out = {};
  for (const s of JSON.parse(buf)) out[s] = fn(s);
  process.stdout.write(JSON.stringify(out));
});
