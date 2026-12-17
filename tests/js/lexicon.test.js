import { describe, expect, it } from "vitest";
import { applyLexicon } from "../../packages/tts-core/src/lexicon.js";

describe("applyLexicon", () => {
  it("replaces whole words, ignoring case", () => {
    const lex = { PAW: "Pa" };
    expect(applyLexicon("PAW-Patrol und paw", lex)).toBe("Pa-Patrol und Pa");
    expect(applyLexicon("PAWS und Spaw", lex)).toBe("PAWS und Spaw");
  });

  it("prefers the longest key and matches phrases", () => {
    const lex = { Paw: "Pa", "Paw Patrol": "Pa Patroll" };
    expect(applyLexicon("Die Paw Patrol, Paw!", lex)).toBe("Die Pa Patroll, Pa!");
  });

  it("treats regex characters in keys literally", () => {
    expect(applyLexicon("C++ und C", { "C++": "C plus plus" })).toBe("C plus plus und C");
  });

  it("returns the text unchanged without entries", () => {
    expect(applyLexicon("Hallo", undefined)).toBe("Hallo");
    expect(applyLexicon("Hallo", {})).toBe("Hallo");
  });
});
