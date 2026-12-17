/**
 * English front end for Kitten TTS 2, a port of kittenml 0.9.9
 * `kittentts2_tiny/frontend` (`english.py`, `phonemize_v1.py`,
 * `__init__.py`): tts_norm -> misaki lexicon -> CMUdict -> BART ->
 * FOLD -> the model vocab, cut into runs of at most MAX_PHON phonemes.
 * No espeak anywhere, as in kittenml's English path.
 */

import { BartG2P } from "./bart.js";
import { MisakiG2P } from "./misaki_en.js";
import { normalize } from "./norm_en.js";

export const MAX_PHON = 350;
const SENT_MULTI = /(?<=[.!?…।])\s+|(?<=[。！？])/u;
const DIGITS = "zero one two three four five six seven eight nine".split(" ");
const TRANSLIT = {
  ø: "o",
  Ø: "O",
  ß: "ss",
  æ: "ae",
  Æ: "AE",
  œ: "oe",
  Œ: "OE",
  ł: "l",
  Ł: "L",
  đ: "d",
  Đ: "D",
  "’": "'",
};
// phonemize_v1.FOLD
const FOLD = [
  ["\u032a", ""],
  ["\u0329", ""],
  ["\u030d", ""],
  ["\u032f", ""],
  ["\u026d", "l"],
  ["\u026b", "l"],
  ["\u0275", "\u00f8"],
  ["\u03b5", "\u025b"],
  ["\u0005", ""],
  ["\u0006", ""],
  ["\u0007", ""],
  ["\u0008", ""],
  ["{", ""],
  ["}", ""],
  ["[", ""],
  ["]", ""],
  ["\u00bf", ""],
  ["\u00a1", ""],
  ["\u202f", " "],
];

/** CMUdict, then the BART, for words misaki's lexicon cannot say. */
export class Fallback {
  constructor(cmu, bart) {
    this.cmu = cmu;
    this.bart = bart;
  }

  _cmu(word) {
    const w = word.toLowerCase();
    if (Object.hasOwn(this.cmu, w)) return this.cmu[w];
    if (w.endsWith("'s") && Object.hasOwn(this.cmu, w.slice(0, -2))) {
      const stem = this.cmu[w.slice(0, -2)];
      const last = stem.at(-1);
      return stem + ("ptkfθ".includes(last) ? "s" : "szʃʒʧʤ".includes(last) ? "ᵻz" : "z");
    }
    return null;
  }

  _word(word) {
    const ps = this._cmu(word);
    if (ps === null && word.includes("-")) {
      return word
        .split("-")
        .filter((p) => p)
        .map((p) => this._word(p))
        .join(" ");
    }
    return ps || this.bart.predict(word);
  }

  say(text) {
    let t = Array.from(text, (c) => TRANSLIT[c] ?? c).join("");
    t = t.normalize("NFKD").replace(/\p{Mn}/gu, "");
    const out = [];
    let i = 0;
    const chars = Array.from(t);
    while (i < chars.length) {
      const c = chars[i];
      if (/[0-9]/.test(c)) {
        let j = i;
        while (j < chars.length && /[0-9]/.test(chars[j])) j++;
        out.push(
          chars
            .slice(i, j)
            .map((d) => this._word(DIGITS[+d]))
            .join(" "),
        );
        i = j;
      } else if (this.bart.hasGrapheme(c)) {
        let j = i;
        while (j < chars.length && this.bart.hasGrapheme(chars[j])) j++;
        const piece = chars
          .slice(i, j)
          .join("")
          .replace(/^['\-.]+|['\-.]+$/g, "");
        if (piece) out.push(this._word(piece));
        i = j;
      } else {
        i++;
      }
    }
    return out.filter((p) => p).join(" ");
  }
}

function* wrap(ps) {
  while (ps.length > MAX_PHON) {
    let cut = ps.lastIndexOf(" ", MAX_PHON - 1);
    cut = cut > 0 ? cut : MAX_PHON;
    yield ps.slice(0, cut);
    ps = ps.slice(cut).trim();
  }
  if (ps) yield ps;
}

export class KittenEnglishG2P {
  /**
   * @param {{ gold: object, silver: object, cmu: object }} lexicon
   * @param {BartG2P} bart
   * @param {Record<string, number>} vocab model vocab (vocab.json)
   */
  constructor(lexicon, bart, vocab) {
    this.fallback = new Fallback(lexicon.cmu, bart);
    this.misaki = new MisakiG2P(lexicon, (text) => this.fallback.say(text) || null);
    // English is filtered with the v1 symbol set (no U+0289), as in training.
    this.vocab = new Set(Object.keys(vocab).filter((k) => k !== "\u0289"));
  }

  /** One G2P call: text -> { text, phonemes } (phonemes within the vocab). */
  phonemize(text, normalise = true) {
    const t = normalise ? normalize(text) : text;
    let ps = this.misaki.call(t).phonemes.trim();
    for (const [src, dst] of FOLD) ps = ps.replaceAll(src, dst);
    ps = Array.from(ps)
      .filter((c) => this.vocab.has(c))
      .join("");
    return { text: t, phonemes: ps };
  }

  /** text -> phoneme runs of at most MAX_PHON symbols (frontend.front_end). */
  chunks(text) {
    const whole = this.phonemize(text || "");
    if (whole.phonemes.length <= MAX_PHON) return whole.phonemes ? [whole.phonemes] : [];
    const chunks = [];
    let cur = "";
    for (const sent of whole.text.split(SENT_MULTI)) {
      if (!sent?.trim()) continue;
      for (const ps of wrap(this.phonemize(sent, false).phonemes)) {
        if (cur && cur.length + 1 + ps.length > MAX_PHON) {
          chunks.push(cur);
          cur = ps;
        } else {
          cur = `${cur} ${ps}`.trim();
        }
      }
    }
    if (cur) chunks.push(cur);
    return chunks;
  }
}

export { BartG2P };
