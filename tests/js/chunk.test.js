import { describe, expect, it } from "vitest";
import { splitText } from "../../packages/tts-core/src/chunk.js";

const norm = (s) => s.replace(/\s+/g, " ").trim();

describe("splitText", () => {
  it("returns no chunks for empty or whitespace input", () => {
    expect(splitText("")).toEqual([]);
    expect(splitText("  \n ")).toEqual([]);
  });

  it("keeps a short sentence whole", () => {
    expect(splitText("Hallo Welt.")).toEqual(["Hallo Welt."]);
  });

  it("splits at sentence ends and keeps punctuation", () => {
    expect(splitText("Hello there. How are you? Fine!")).toEqual([
      "Hello there.",
      "How are you?",
      "Fine!",
    ]);
  });

  it("keeps closing quotes with their sentence", () => {
    expect(splitText("Er sagte: „Komm.“ Dann ging er.")).toEqual([
      "Er sagte: „Komm.“",
      "Dann ging er.",
    ]);
  });

  it("does not split after abbreviations, initials or ordinals", () => {
    const text = "Dr. Müller kommt z. B. am 3. Mai. Mr. J. Smith, e.g. tomorrow.";
    expect(splitText(text)).toEqual([
      "Dr. Müller kommt z. B. am 3. Mai.",
      "Mr. J. Smith, e.g. tomorrow.",
    ]);
  });

  it("does not split decimals", () => {
    expect(splitText("Pi is 3.14 roughly.")).toEqual(["Pi is 3.14 roughly."]);
  });

  it("keeps the first chunk short by splitting at a clause", () => {
    const text =
      "Wenn morgen die Sonne scheint, gehen wir alle zusammen an den See und schwimmen dort.";
    const chunks = splitText(text, { firstChunkChars: 40 });
    expect(chunks[0]).toBe("Wenn morgen die Sonne scheint,");
    expect(norm(chunks.join(" "))).toBe(norm(text));
  });

  it("falls back to a word boundary when no clause fits", () => {
    const text = "one two three four five six seven eight nine ten eleven twelve.";
    const chunks = splitText(text, { firstChunkChars: 20, maxChunkChars: 200 });
    expect(chunks[0].length).toBeLessThanOrEqual(20);
    expect(chunks[0]).toBe("one two three four");
    expect(chunks).toHaveLength(2);
    expect(norm(chunks.join(" "))).toBe(norm(text));
  });

  it("bounds later chunks by maxChunkChars", () => {
    const sentence = Array.from({ length: 40 }, (_, i) => `word${i}`).join(" ");
    const text = `Short. ${sentence}.`;
    const chunks = splitText(text, { maxChunkChars: 50 });
    expect(chunks[0]).toBe("Short.");
    for (const c of chunks) expect(c.length).toBeLessThanOrEqual(50);
    expect(norm(chunks.join(" "))).toBe(norm(text));
  });

  it("does not cut a single token longer than the limit", () => {
    const long = "x".repeat(30);
    expect(splitText(`${long} y`, { firstChunkChars: 10 })).toEqual([long, "y"]);
  });

  it("splits at a spaced dash", () => {
    const text = "Das ist gut – aber das andere ist noch viel besser als gedacht.";
    expect(splitText(text, { firstChunkChars: 30 })[0]).toBe("Das ist gut –");
  });

  it("preserves all text across a longer paragraph", () => {
    const text =
      "The quick brown fox jumps over the lazy dog, and then it runs away into the forest. " +
      "Nobody saw it again; some say it moved to another country. Others disagree!";
    expect(norm(splitText(text).join(" "))).toBe(norm(text));
  });
});
