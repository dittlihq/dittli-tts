import { describe, expect, it } from "vitest";
import {
  chunks,
  graphemeToPhonemeDE,
  MAX_PHON,
  phonemize,
} from "../../packages/tts-de/src/g2p_de.js";

describe("German G2P (Kitten)", () => {
  it("phonemizes a sentence with punctuation", () => {
    expect(phonemize("Guten Morgen, wie geht es dir?")).toBe("ɡˈuːtən mˈɔɾɡən, viː ɡˈeːt ɛs diːɾ?");
  });

  it("returns { chunks } for the engine", () => {
    expect(graphemeToPhonemeDE("Hallo Welt.")).toEqual({ chunks: ["hˈaloː vˈɛlt."] });
    expect(graphemeToPhonemeDE("")).toEqual({ chunks: [] });
  });

  it("splits long text into runs of at most MAX_PHON", () => {
    const runs = chunks("Hallo Welt. ".repeat(60));
    expect(runs.length).toBeGreaterThan(1);
    for (const r of runs) expect(r.length).toBeLessThanOrEqual(MAX_PHON);
  });
});
