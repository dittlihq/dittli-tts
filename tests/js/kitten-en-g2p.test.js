/**
 * @dittli/tts-kitten-en G2P parity against kittenml 0.9.9's English front
 * end (tts_norm -> misaki + spaCy -> CMUdict -> BART), the pipeline the
 * Pico training text went through. Fixtures were generated in a dev-only
 * Python env with espeak blocked; see docs/2026-12-17_PLAN_KITTEN_PICO.md.
 *
 * The JS port has no spaCy, so POS-dependent words can differ. The test
 * pins a floor so the rule tagger does not regress.
 */

import fs from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";
import { float16ToFloat32 } from "../../packages/tts-core/src/kitten.js";
import { BartG2P, KittenEnglishG2P } from "../../packages/tts-kitten-en/src/g2p_kitten_en.js";
import { normalize } from "../../packages/tts-kitten-en/src/norm_en.js";
import { cardinal, ordinal, year } from "../../packages/tts-kitten-en/src/num2words_en.js";
import normRef from "./fixtures/kitten_en_norm_reference.json" with { type: "json" };
import reference from "./fixtures/kitten_en_reference.json" with { type: "json" };

const ASSETS = path.resolve(__dirname, "../../packages/tts-kitten-en/assets/kitten-en");

function loadG2P() {
  const read = (f) => fs.readFileSync(path.join(ASSETS, f));
  const manifest = JSON.parse(read("g2p_bart.json"));
  const bin = read("g2p_bart.bin");
  const weights = float16ToFloat32(new Uint16Array(bin.buffer, bin.byteOffset, bin.byteLength / 2));
  const vocab = JSON.parse(read("metadata.json")).vocab;
  return new KittenEnglishG2P(
    JSON.parse(read("lexicon.json")),
    new BartG2P(manifest, weights),
    vocab,
  );
}

describe("num2words_en", () => {
  it.each([
    [0, "zero"],
    [101, "one hundred and one"],
    [1100, "one thousand, one hundred"],
    [1001001, "one million, one thousand and one"],
  ])("cardinal(%i)", (n, want) => expect(cardinal(n)).toBe(want));

  it.each([
    [1, "first"],
    [12, "twelfth"],
    [20, "twentieth"],
    [1023, "one thousand and twenty-third"],
  ])("ordinal(%i)", (n, want) => expect(ordinal(n)).toBe(want));

  it.each([
    [1905, "nineteen oh-five"],
    [2000, "two thousand"],
    [2009, "two thousand and nine"],
    [2010, "twenty ten"],
    [1100, "eleven hundred"],
  ])("year(%i)", (n, want) => expect(year(n)).toBe(want));
});

describe("normalize (tts_norm port)", () => {
  it.each(normRef)("%s", (input, want) => expect(normalize(input)).toBe(want));
});

describe("Kitten English G2P parity", { timeout: 60000 }, () => {
  const g2p = loadG2P();
  const results = reference.map((r) => ({
    text: r.text,
    want: r.chunks.join(" | "),
    got: g2p.chunks(r.text).join(" | "),
  }));

  it("matches the reference on at least 95% of corpus lines", () => {
    const same = results.filter((r) => r.got === r.want).length;
    expect(same / results.length).toBeGreaterThanOrEqual(0.95);
  });

  it("differs on under 1% of words", () => {
    let words = 0;
    let bad = 0;
    for (const r of results) {
      const g = r.got.split(" ");
      const w = r.want.split(" ");
      words += w.length;
      if (g.length !== w.length) bad += Math.abs(g.length - w.length) + 1;
      else bad += g.filter((x, i) => x !== w[i]).length;
    }
    expect(bad / words).toBeLessThan(0.01);
  });

  it("keeps runs within 350 phonemes and splits long text", () => {
    const long = reference
      .slice(150, 175)
      .map((r) => r.text)
      .join(" ");
    const chunks = g2p.chunks(long);
    expect(chunks.length).toBeGreaterThan(1);
    for (const c of chunks) expect(c.length).toBeLessThanOrEqual(350);
  });

  it("returns no runs for empty input", () => {
    expect(g2p.chunks("")).toEqual([]);
    expect(g2p.chunks("   ")).toEqual([]);
  });
});
