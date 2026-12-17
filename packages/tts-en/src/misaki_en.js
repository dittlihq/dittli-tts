/**
 * US English lexicon G2P, a port of misaki 0.9.4 `en.py` (Apache-2.0,
 * hexgrad) as used to phonemise the Kitten TTS 2 training text.
 *
 * Differences from the Python original, all forced by the browser:
 * - spaCy's tokenizer and `en_core_web_sm` tagger are replaced by a
 *   whitespace/punctuation tokenizer and a small rule-based tagger
 *   (`tagTokens`). Tags only steer a handful of rules (a/an/am/the/to/in,
 *   proper nouns, POS-dependent heteronyms), so most words are unaffected.
 * - Markdown-style `[text](/phonemes/)` overrides (misaki `preprocess`)
 *   are not supported.
 * - British English is not ported (the Pico model is US English).
 *
 * Rule order, stress handling and number reading follow the Python code
 * line by line; keep it that way so parity tests stay meaningful.
 */

import { cardinal, floatCardinal, ordinal, year } from "./num2words_en.js";

const DIPHTHONGS = new Set("AIOQWYʤʧ");
const SUBTOKEN_JUNKS = new Set("',-._‘’/");
const PUNCTS = new Set(';:,.!?—…"“”');
const NON_QUOTE_PUNCTS = new Set(Array.from(PUNCTS).filter((p) => !'"“”'.includes(p)));
const CONSONANTS = new Set("bdfhjklmnpstvwzðŋɡɹɾʃʒʤʧθ");
const US_TAUS = new Set("AIOWYiuæɑəɛɪɹʊʌ");
const VOWELS = new Set("AIOQWYaiuæɑɒɔəɛɜɪʊʌᵻ");
const CURRENCIES = { $: ["dollar", "cent"], "£": ["pound", "pence"], "€": ["euro", "cent"] };
const ORDINALS = new Set(["st", "nd", "rd", "th"]);
const ADD_SYMBOLS = { ".": "dot", "/": "slash" };
const SYMBOLS = { "%": "percent", "&": "and", "+": "plus", "@": "at" };
const PRIMARY = "ˈ";
const SECONDARY = "ˌ";
const PUNCT_TAG_PHONEMES = { "-LRB-": "(", "-RRB-": ")", "``": "“", '""': "”", "''": "”" };

const SUBTOKEN_RE =
  /^['‘’]+|\p{Lu}(?=\p{Lu}\p{Ll})|(?:^-)?(?:\d?[,.]?\d)+|[-_]+|['‘’]{2,}|\p{L}*?(?:['‘’]\p{L})*?\p{Ll}(?=\p{Lu})|\p{L}+(?:['‘’]\p{L})*|[^-_\p{L}'‘’\d]|['‘’]+$/gu;

// ---- Python str helpers ------------------------------------------------

const lower = (s) => s.toLowerCase();
const upper = (s) => s.toUpperCase();
const isAlpha = (s) => s.length > 0 && /^\p{L}+$/u.test(s);
const isDigit = (s) => /^[0-9]+$/.test(s);
const capitalize = (s) => (s ? upper(s[0]) + lower(s.slice(1)) : s);
const isLexiconChars = (s) => /^['\-A-Za-z]*$/.test(s);
const strip = (s, chars) => {
  let a = 0;
  let b = s.length;
  while (a < b && chars.includes(s[a])) a++;
  while (b > a && chars.includes(s[b - 1])) b--;
  return s.slice(a, b);
};

function stressWeight(ps) {
  if (!ps) return 0;
  let w = 0;
  for (const c of ps) w += DIPHTHONGS.has(c) ? 2 : 1;
  return w;
}

function hasVowel(ps) {
  for (const c of ps) if (VOWELS.has(c)) return true;
  return false;
}

function restress(ps) {
  const chars = Array.from(ps);
  const items = chars.map((c, i) => [i, c]);
  for (let i = 0; i < chars.length; i++) {
    if (chars[i] === PRIMARY || chars[i] === SECONDARY) {
      let j = i;
      while (j < chars.length && !VOWELS.has(chars[j])) j++;
      items[i] = [j - 0.5, chars[i]];
    }
  }
  items.sort((a, b) => a[0] - b[0]);
  return items.map((x) => x[1]).join("");
}

export function applyStress(ps, stress) {
  if (stress === null || stress === undefined || ps === null || ps === undefined) return ps;
  const hasP = ps.includes(PRIMARY);
  const hasS = ps.includes(SECONDARY);
  if (stress < -1) return ps.replaceAll(PRIMARY, "").replaceAll(SECONDARY, "");
  if (stress === -1 || ((stress === 0 || stress === -0.5) && hasP)) {
    return ps.replaceAll(SECONDARY, "").replaceAll(PRIMARY, SECONDARY);
  }
  if ((stress === 0 || stress === 0.5 || stress === 1) && !hasP && !hasS) {
    return hasVowel(ps) ? restress(SECONDARY + ps) : ps;
  }
  if (stress >= 1 && !hasP && hasS) return ps.replaceAll(SECONDARY, PRIMARY);
  if (stress > 1 && !hasP && !hasS) return hasVowel(ps) ? restress(PRIMARY + ps) : ps;
  return ps;
}

// ---- tokens ------------------------------------------------------------

function makeToken(text, tag, whitespace, extra = {}) {
  return {
    text,
    tag,
    whitespace,
    phonemes: null,
    rating: null,
    isHead: true,
    alias: null,
    stress: null,
    currency: null,
    numFlags: "",
    prespace: false,
    ...extra,
  };
}

function mergeTokens(tokens, unk = null) {
  const stress = new Set(tokens.filter((t) => t.stress !== null).map((t) => t.stress));
  const currency = tokens.filter((t) => t.currency !== null).map((t) => t.currency);
  const ratings = tokens.map((t) => t.rating);
  let phonemes = null;
  if (unk !== null) {
    phonemes = "";
    for (const tk of tokens) {
      if (tk.prespace && phonemes && !/\s$/.test(phonemes) && tk.phonemes) phonemes += " ";
      phonemes += tk.phonemes === null ? unk : tk.phonemes;
    }
  }
  const weight = (t) => Array.from(t.text).reduce((s, c) => s + (c === lower(c) ? 1 : 2), 0);
  let tagTok = tokens[0];
  for (const t of tokens) if (weight(t) > weight(tagTok)) tagTok = t;
  const flags = new Set();
  for (const t of tokens) for (const c of t.numFlags) flags.add(c);
  return makeToken(
    tokens
      .slice(0, -1)
      .map((t) => t.text + t.whitespace)
      .join("") + tokens[tokens.length - 1].text,
    tagTok.tag,
    tokens[tokens.length - 1].whitespace,
    {
      phonemes,
      isHead: tokens[0].isHead,
      stress: stress.size === 1 ? [...stress][0] : null,
      currency: currency.length ? currency.sort().at(-1) : null,
      numFlags: [...flags].sort().join(""),
      prespace: tokens[0].prespace,
      rating: ratings.includes(null) ? null : Math.min(...ratings),
    },
  );
}

// ---- lexicon -----------------------------------------------------------

/** Read-only view of misaki's `grow_dictionary(d)` without materialising it. */
class GrownDict {
  constructor(d) {
    this.d = d;
  }
  _key(k) {
    if (Object.hasOwn(this.d, k)) return k;
    if (k.length < 2) return undefined;
    const lo = lower(k);
    if (k !== lo && k === capitalize(lo) && lo !== capitalize(lo) && Object.hasOwn(this.d, lo)) {
      return lo;
    }
    if (k === lo) {
      const cap = capitalize(k);
      if (cap !== k && Object.hasOwn(this.d, cap)) return cap;
    }
    return undefined;
  }
  has(k) {
    return this._key(k) !== undefined;
  }
  get(k) {
    const key = this._key(k);
    return key === undefined ? undefined : this.d[key];
  }
}

function parentTag(tag) {
  if (tag === null || tag === undefined) return tag;
  if (tag.startsWith("VB")) return "VERB";
  if (tag.startsWith("NN")) return "NOUN";
  if (tag.startsWith("ADV") || tag.startsWith("RB")) return "ADV";
  if (tag.startsWith("ADJ") || tag.startsWith("JJ")) return "ADJ";
  return tag;
}

export class Lexicon {
  constructor({ gold, silver }) {
    this.golds = new GrownDict(gold);
    this.silvers = new GrownDict(silver);
    this.capStresses = [0.5, 2];
  }

  getNNP(word) {
    const ps = [];
    for (const c of word) {
      if (!isAlpha(c)) continue;
      const p = this.golds.get(upper(c));
      if (p === undefined || p === null) return [null, null];
      ps.push(p);
    }
    const stressed = applyStress(ps.join(""), 0);
    const i = stressed.lastIndexOf(SECONDARY);
    const out = i < 0 ? stressed : stressed.slice(0, i) + PRIMARY + stressed.slice(i + 1);
    return [out, 3];
  }

  getSpecialCase(word, tag, stress, ctx) {
    if (tag === "ADD" && word in ADD_SYMBOLS)
      return this.lookup(ADD_SYMBOLS[word], null, -0.5, ctx);
    if (Object.hasOwn(SYMBOLS, word)) return this.lookup(SYMBOLS[word], null, null, ctx);
    const inner = strip(word, ".");
    if (
      inner.includes(".") &&
      isAlpha(word.replaceAll(".", "")) &&
      Math.max(...word.split(".").map((p) => p.length)) < 3
    ) {
      return this.getNNP(word);
    }
    if (word === "a" || word === "A") return [tag === "DT" ? "ɐ" : "ˈA", 4];
    if (word === "am" || word === "Am" || word === "AM") {
      if (tag?.startsWith("NN")) return this.getNNP(word);
      if (ctx.futureVowel === null || word !== "am" || (stress && stress > 0)) {
        return [this.golds.get("am"), 4];
      }
      return ["ɐm", 4];
    }
    if (word === "an" || word === "An" || word === "AN") {
      if (word === "AN" && tag?.startsWith("NN")) return this.getNNP(word);
      return ["ɐn", 4];
    }
    if (word === "I" && tag === "PRP") return [`${SECONDARY}I`, 4];
    if ((word === "by" || word === "By" || word === "BY") && parentTag(tag) === "ADV") {
      return ["bˈI", 4];
    }
    if (word === "to" || word === "To" || (word === "TO" && (tag === "TO" || tag === "IN"))) {
      const v = ctx.futureVowel;
      return [v === null ? this.golds.get("to") : v ? "tʊ" : "tə", 4];
    }
    if (word === "in" || word === "In" || (word === "IN" && tag !== "NNP")) {
      const s = ctx.futureVowel === null || tag !== "IN" ? PRIMARY : "";
      return [`${s}ɪn`, 4];
    }
    if (word === "the" || word === "The" || (word === "THE" && tag === "DT")) {
      return [ctx.futureVowel === true ? "ði" : "ðə", 4];
    }
    if (tag === "IN" && /^vs\.?$/i.test(word)) return this.lookup("versus", null, null, ctx);
    if (word === "used" || word === "Used" || word === "USED") {
      const used = this.golds.get("used");
      if ((tag === "VBD" || tag === "JJ") && ctx.futureTo) return [used.VBD, 4];
      return [used.DEFAULT, 4];
    }
    return [null, null];
  }

  isKnown(word, _tag) {
    if (this.golds.has(word) || Object.hasOwn(SYMBOLS, word) || this.silvers.has(word)) return true;
    if (!isAlpha(word) || !isLexiconChars(word)) return false;
    if (word.length === 1) return true;
    if (word === upper(word) && this.golds.has(lower(word))) return true;
    const rest = word.slice(1);
    return rest === upper(rest);
  }

  lookup(word, tag, stress, ctx) {
    let isNNP = null;
    if (word === upper(word) && !this.golds.has(word)) {
      word = lower(word);
      isNNP = tag === "NNP";
    }
    let ps = this.golds.get(word);
    let rating = 4;
    if (ps === undefined && !isNNP) {
      ps = this.silvers.get(word);
      rating = 3;
    }
    if (ps !== null && typeof ps === "object") {
      if (ctx && ctx.futureVowel === null && Object.hasOwn(ps, "None")) tag = "None";
      else if (!Object.hasOwn(ps, tag)) tag = parentTag(tag);
      ps = Object.hasOwn(ps, tag) ? ps[tag] : ps.DEFAULT;
    }
    if (ps === undefined) ps = null;
    if (ps === null || (isNNP && !ps.includes(PRIMARY))) {
      const [nnp, r] = this.getNNP(word);
      if (nnp !== null) return [nnp, r];
    }
    return [applyStress(ps, stress), rating];
  }

  _s(stem) {
    if (!stem) return null;
    const last = stem.at(-1);
    if ("ptkfθ".includes(last)) return `${stem}s`;
    if ("szʃʒʧʤ".includes(last)) return `${stem}ᵻz`;
    return `${stem}z`;
  }

  stemS(word, tag, stress, ctx) {
    if (word.length < 3 || !word.endsWith("s")) return [null, null];
    let stem;
    if (!word.endsWith("ss") && this.isKnown(word.slice(0, -1), tag)) stem = word.slice(0, -1);
    else if (
      (word.endsWith("'s") || (word.length > 4 && word.endsWith("es") && !word.endsWith("ies"))) &&
      this.isKnown(word.slice(0, -2), tag)
    ) {
      stem = word.slice(0, -2);
    } else if (
      word.length > 4 &&
      word.endsWith("ies") &&
      this.isKnown(`${word.slice(0, -3)}y`, tag)
    ) {
      stem = `${word.slice(0, -3)}y`;
    } else return [null, null];
    const [ps, rating] = this.lookup(stem, tag, stress, ctx);
    return [this._s(ps), rating];
  }

  _ed(stem) {
    if (!stem) return null;
    const last = stem.at(-1);
    if ("pkfθʃsʧ".includes(last)) return `${stem}t`;
    if (last === "d") return `${stem}ᵻd`;
    if (last !== "t") return `${stem}d`;
    if (stem.length < 2) return `${stem}ɪd`;
    if (US_TAUS.has(stem.at(-2))) return `${stem.slice(0, -1)}ɾᵻd`;
    return `${stem}ᵻd`;
  }

  stemEd(word, tag, stress, ctx) {
    if (word.length < 4 || !word.endsWith("d")) return [null, null];
    let stem;
    if (!word.endsWith("dd") && this.isKnown(word.slice(0, -1), tag)) stem = word.slice(0, -1);
    else if (
      word.length > 4 &&
      word.endsWith("ed") &&
      !word.endsWith("eed") &&
      this.isKnown(word.slice(0, -2), tag)
    ) {
      stem = word.slice(0, -2);
    } else return [null, null];
    const [ps, rating] = this.lookup(stem, tag, stress, ctx);
    return [this._ed(ps), rating];
  }

  _ing(stem) {
    if (!stem) return null;
    if (stem.length > 1 && stem.at(-1) === "t" && US_TAUS.has(stem.at(-2))) {
      return `${stem.slice(0, -1)}ɾɪŋ`;
    }
    return `${stem}ɪŋ`;
  }

  stemIng(word, tag, stress, ctx) {
    if (word.length < 5 || !word.endsWith("ing")) return [null, null];
    let stem;
    if (word.length > 5 && this.isKnown(word.slice(0, -3), tag)) stem = word.slice(0, -3);
    else if (this.isKnown(`${word.slice(0, -3)}e`, tag)) stem = `${word.slice(0, -3)}e`;
    else if (
      word.length > 5 &&
      /([bcdgklmnprstvxz])\1ing$|cking$/.test(word) &&
      this.isKnown(word.slice(0, -4), tag)
    ) {
      stem = word.slice(0, -4);
    } else return [null, null];
    const [ps, rating] = this.lookup(stem, tag, stress, ctx);
    return [this._ing(ps), rating];
  }

  getWord(word, tag, stress, ctx) {
    const special = this.getSpecialCase(word, tag, stress, ctx);
    if (special[0] !== null && special[0] !== undefined) return special;
    const wl = lower(word);
    if (
      word.length > 1 &&
      isAlpha(word.replaceAll("'", "")) &&
      word !== wl &&
      (tag !== "NNP" || word.length > 7) &&
      !this.golds.has(word) &&
      !this.silvers.has(word) &&
      (word === upper(word) || word.slice(1) === lower(word.slice(1))) &&
      (this.golds.has(wl) ||
        this.silvers.has(wl) ||
        [this.stemS, this.stemEd, this.stemIng].some(
          (fn) => fn.call(this, wl, tag, stress, ctx)[0],
        ))
    ) {
      word = wl;
    }
    if (this.isKnown(word, tag)) return this.lookup(word, tag, stress, ctx);
    if (word.endsWith("s'") && this.isKnown(`${word.slice(0, -2)}'s`, tag)) {
      return this.lookup(`${word.slice(0, -2)}'s`, tag, stress, ctx);
    }
    if (word.endsWith("'") && this.isKnown(word.slice(0, -1), tag)) {
      return this.lookup(word.slice(0, -1), tag, stress, ctx);
    }
    let r = this.stemS(word, tag, stress, ctx);
    if (r[0] !== null) return r;
    r = this.stemEd(word, tag, stress, ctx);
    if (r[0] !== null) return r;
    r = this.stemIng(word, tag, stress === null ? 0.5 : stress, ctx);
    if (r[0] !== null) return r;
    return [null, null];
  }

  static isCurrency(word) {
    if (!word.includes(".")) return true;
    if (word.split(".").length - 1 > 1) return false;
    const cents = word.split(".")[1];
    // Python compares set(cents) == {0} (int): never true, kept for parity.
    return cents.length < 3;
  }

  getNumber(word, currency, isHead, numFlags) {
    const sm = /[a-z']+$/.exec(word);
    const suffix = sm ? sm[0] : null;
    if (suffix) word = word.slice(0, -suffix.length);
    const result = [];
    if (word.startsWith("-")) {
      result.push(this.lookup("minus", null, null, null));
      word = word.slice(1);
    }
    const extendNum = (num, first = true, isWords = false) => {
      const text = isWords ? num : cardinal(BigInt(num));
      const splits = text.split(/[^a-z]+/);
      splits.forEach((w, i) => {
        if (w !== "and" || numFlags.includes("&")) {
          if (first && i === 0 && splits.length > 1 && w === "one" && numFlags.includes("a")) {
            result.push(["ə", 4]);
          } else {
            result.push(this.lookup(w, null, w === "point" ? -2 : null, null));
          }
        } else if (w === "and" && numFlags.includes("n") && result.length) {
          const last = result.at(-1);
          result[result.length - 1] = [`${last[0]}ən`, last[1]];
        }
      });
    };
    if (isDigit(word) && ORDINALS.has(suffix)) {
      extendNum(ordinal(BigInt(word)), true, true);
    } else if (!result.length && word.length === 4 && !(currency in CURRENCIES) && isDigit(word)) {
      extendNum(year(Number(word)), true, true);
    } else if (!isHead && !word.includes(".")) {
      const num = word.replaceAll(",", "");
      if (num[0] === "0" || num.length > 3) {
        for (const n of num) extendNum(n, false);
      } else if (num.length === 3 && !num.endsWith("00")) {
        extendNum(num[0]);
        if (num[1] === "0") {
          result.push(this.lookup("O", null, -2, null));
          extendNum(num[2], false);
        } else {
          extendNum(num.slice(1), false);
        }
      } else {
        extendNum(num);
      }
    } else if (word.split(".").length - 1 > 1 || !isHead) {
      let first = true;
      for (const num of word.replaceAll(",", "").split(".")) {
        if (!num) {
          // skip
        } else if (
          num[0] === "0" ||
          (num.length !== 2 && Array.from(num.slice(1)).some((n) => n !== "0"))
        ) {
          for (const n of num) extendNum(n, false);
        } else {
          extendNum(num, first);
        }
        first = false;
      }
    } else if (currency in CURRENCIES && Lexicon.isCurrency(word)) {
      const parts = word.replaceAll(",", "").split(".");
      const units = CURRENCIES[currency];
      let pairs = parts
        .slice(0, units.length)
        .map((num, i) => [num ? Number.parseInt(num, 10) : 0, units[i]]);
      if (pairs.length > 1) {
        if (pairs[1][0] === 0) pairs = pairs.slice(0, 1);
        else if (pairs[0][0] === 0) pairs = pairs.slice(1);
      }
      pairs.forEach(([num, unit], i) => {
        if (i > 0) result.push(this.lookup("and", null, null, null));
        extendNum(String(num), i === 0);
        result.push(
          Math.abs(num) !== 1 && unit !== "pence"
            ? this.stemS(`${unit}s`, null, null, null)
            : this.lookup(unit, null, null, null),
        );
      });
    } else {
      let text;
      if (isDigit(word)) text = cardinal(BigInt(word));
      else if (!word.includes(".")) {
        const n = BigInt(word.replaceAll(",", ""));
        text = ORDINALS.has(suffix) ? ordinal(n) : cardinal(n);
      } else {
        const w = word.replaceAll(",", "");
        if (w[0] === ".") {
          text = `point ${Array.from(w.slice(1), (n) => cardinal(BigInt(n))).join(" ")}`;
        } else {
          text = floatCardinal(w);
        }
      }
      extendNum(text, true, true);
    }
    if (!result.length) return [null, null];
    const ps = result.map(([p]) => p).join(" ");
    const rating = Math.min(...result.map(([, r]) => r));
    if (suffix === "s" || suffix === "'s") return [this._s(ps), rating];
    if (suffix === "ed" || suffix === "'d") return [this._ed(ps), rating];
    if (suffix === "ing") return [this._ing(ps), rating];
    return [ps, rating];
  }

  appendCurrency(ps, currency) {
    if (!currency) return ps;
    const c = CURRENCIES[currency];
    const word = c ? this.stemS(`${c[0]}s`, null, null, null)[0] : null;
    return word ? `${ps} ${word}` : ps;
  }

  static isNumber(word, isHead) {
    if (!/[0-9]/.test(word)) return false;
    for (const s of ["ing", "'d", "ed", "'s", ...ORDINALS, "s"]) {
      if (word.endsWith(s)) {
        word = word.slice(0, -s.length);
        break;
      }
    }
    return Array.from(word).every(
      (c, i) => isDigit(c) || c === "," || c === "." || (isHead && i === 0 && c === "-"),
    );
  }

  call(tk, ctx) {
    let word = (tk.alias === null ? tk.text : tk.alias).replaceAll("‘", "'").replaceAll("’", "'");
    word = word.normalize("NFKC");
    const stress = word === lower(word) ? null : this.capStresses[word === upper(word) ? 1 : 0];
    const [ps, rating] = this.getWord(word, tk.tag, stress, ctx);
    if (ps !== null && ps !== undefined) {
      return [applyStress(this.appendCurrency(ps, tk.currency), tk.stress), rating];
    }
    if (Lexicon.isNumber(word, tk.isHead)) {
      const [nps, nr] = this.getNumber(word, tk.currency, tk.isHead, tk.numFlags);
      return [applyStress(nps, tk.stress), nr];
    }
    return [null, null];
  }
}

// ---- tokenizer + tagger (stand-in for spaCy en_core_web_sm) -------------

const DETERMINERS = new Set(
  "the a an my your his her its our their this that these those some any no every each another which what whose".split(
    " ",
  ),
);
// Base form follows these ("to read", "will live").
const BASE_VERB_CUES = new Set(
  "to will would can could should may might must shall cannot can't won't don't doesn't didn't not".split(
    " ",
  ),
);
// A finite verb follows a subject ("I read", "they live").
const SUBJECTS = new Set("i you we they he she it who".split(" "));
const BE_FORMS = new Set("be is was were are been being am 's".split(" "));
// A verb usually precedes these ("read it", "close the door").
const OBJECT_CUES = new Set(
  "the a an it him her them me us this these those my your his our their".split(" "),
);
// "that" introduces a clause before these (IN), else it is a determiner.
const CLAUSE_CUES = new Set("i you he she it we they the a an there".split(" "));
const PREPOSITIONS = new Set(
  "in of on at by for with from into onto about over under after before between through during without within against among upon".split(
    " ",
  ),
);
const LEADING_PUNCT = /^["“”([]/;
const TRAILING_PUNCT = /["“”)\],.!?;:…]$/;

/**
 * Split text into word and punctuation tokens with their trailing
 * whitespace, roughly as spaCy's English tokenizer does for normalised
 * text. Clitics are left attached: misaki merges space-less token runs
 * and looks the whole run up first.
 */
export function tokenize(text) {
  const tokens = [];
  const re = /(\S+)(\s*)/g;
  for (const m of text.matchAll(re)) {
    let chunk = m[1];
    const ws = m[2] ? " " : "";
    const lead = [];
    const trail = [];
    if (/^\p{L}(\.\p{L})+\.?$/u.test(chunk) || /^-+$/.test(chunk) || /^\.{2,}$/.test(chunk)) {
      tokens.push(makeToken(chunk, null, ws));
      continue;
    }
    while (chunk.length > 1 && LEADING_PUNCT.test(chunk)) {
      lead.push(chunk[0]);
      chunk = chunk.slice(1);
    }
    while (chunk.length > 1 && TRAILING_PUNCT.test(chunk)) {
      // "..." stays one token
      const dots = /\.{2,}$/.exec(chunk);
      if (dots && dots[0].length < chunk.length) {
        trail.unshift(dots[0]);
        chunk = chunk.slice(0, -dots[0].length);
        continue;
      }
      trail.unshift(chunk.at(-1));
      chunk = chunk.slice(0, -1);
    }
    for (const p of lead) tokens.push(makeToken(p, null, ""));
    tokens.push(makeToken(chunk, null, trail.length ? "" : ws));
    trail.forEach((p, i) => {
      tokens.push(makeToken(p, null, i === trail.length - 1 ? ws : ""));
    });
  }
  return tokens;
}

const isPunctToken = (t) => !/[\p{L}\p{N}]/u.test(t);

/** Assign Penn-style tags misaki's rules look at. */
export function tagTokens(tokens, lexicon) {
  let sentenceStart = true;
  let openQuote = true;
  for (let i = 0; i < tokens.length; i++) {
    const tk = tokens[i];
    const t = tk.text;
    if (isPunctToken(t)) {
      if (t === '"' || t === "“" || t === "”") {
        tk.tag = t === "“" || (t === '"' && openQuote) ? "``" : "''";
        if (t === '"') openQuote = !openQuote;
      } else if (t === "(") tk.tag = "-LRB-";
      else if (t === ")") tk.tag = "-RRB-";
      else if (t === "-" || t === "–") tk.tag = ":";
      else if (t in CURRENCIES) tk.tag = "$";
      else if (/^[.!?]+$/.test(t) || t === "...") {
        tk.tag = ".";
        sentenceStart = true;
        continue;
      } else if (/^[,]$/.test(t)) tk.tag = ",";
      else if (/^[;:—…]+$/.test(t)) tk.tag = ":";
      else tk.tag = "NFP";
      continue;
    }
    const lo = lower(t);
    const prev = i > 0 ? lower(tokens[i - 1].text) : "";
    if (/^[\d.,]+$/.test(t) && /\d/.test(t)) tk.tag = "CD";
    else if (t === "I") tk.tag = "PRP";
    else if (lo === "a" || lo === "an" || lo === "the") {
      tk.tag = t === "A" && !sentenceStart ? "NNP" : "DT";
    } else if (lo === "that") {
      tk.tag = CLAUSE_CUES.has(lower(tokens[i + 1]?.text ?? "")) ? "IN" : "DT";
    } else if (lo === "to") tk.tag = "TO";
    else if (PREPOSITIONS.has(lo)) tk.tag = "IN";
    else if (lo === "used") tk.tag = BE_FORMS.has(prev) ? "VBN" : "VBD";
    else if (t.length > 1 && t === upper(t) && /\p{Lu}/u.test(t)) tk.tag = "NNP";
    else if (/^\p{Lu}/u.test(t) && !sentenceStart) tk.tag = "NNP";
    else if (
      /^\p{Lu}/u.test(t) &&
      sentenceStart &&
      !lexicon.golds.has(lo) &&
      !lexicon.silvers.has(lo)
    ) {
      tk.tag = "NNP";
    } else if (DETERMINERS.has(prev) || prev.endsWith("'s")) {
      tk.tag = "NN";
    } else if (BE_FORMS.has(prev)) tk.tag = "VBN";
    else if (BASE_VERB_CUES.has(prev)) tk.tag = "VB";
    else if (
      SUBJECTS.has(prev) ||
      tokens[i - 1]?.tag === "NNP" ||
      OBJECT_CUES.has(lower(tokens[i + 1]?.text ?? ""))
    ) {
      tk.tag = "VBD";
    } else tk.tag = null;
    sentenceStart = false;
  }
  return tokens;
}

// ---- G2P ---------------------------------------------------------------

function retokenize(tokens) {
  const words = [];
  let currency = null;
  tokens.forEach((token, i) => {
    let tks;
    if (token.alias === null && token.phonemes === null) {
      tks = Array.from(token.text.matchAll(SUBTOKEN_RE), (m) =>
        makeToken(m[0], token.tag, "", { numFlags: token.numFlags, stress: token.stress }),
      );
      if (!tks.length) tks = [makeToken(token.text, token.tag, "")];
    } else {
      tks = [token];
    }
    tks[tks.length - 1].whitespace = token.whitespace;
    tks.forEach((tk, j) => {
      if (tk.alias !== null || tk.phonemes !== null) {
        // keep
      } else if (tk.tag === "$" && tk.text in CURRENCIES) {
        currency = tk.text;
        tk.phonemes = "";
        tk.rating = 4;
      } else if (tk.tag === ":" && (tk.text === "-" || tk.text === "–")) {
        tk.phonemes = "—";
        tk.rating = 3;
      } else if (
        [".", ",", "-LRB-", "-RRB-", "``", '""', "''", ":", "$", "#", "NFP"].includes(tk.tag) &&
        !Array.from(tk.text).every((c) => /[a-z]/.test(lower(c)))
      ) {
        tk.phonemes =
          PUNCT_TAG_PHONEMES[tk.tag] ??
          Array.from(tk.text)
            .filter((c) => PUNCTS.has(c))
            .join("");
        tk.rating = 4;
      } else if (currency !== null) {
        if (tk.tag !== "CD") currency = null;
        else if (j + 1 === tks.length && (i + 1 === tokens.length || tokens[i + 1].tag !== "CD")) {
          tk.currency = currency;
        }
      } else if (
        j > 0 &&
        j < tks.length - 1 &&
        tk.text === "2" &&
        isAlpha(tks[j - 1].text.at(-1) + tks[j + 1].text[0])
      ) {
        tk.alias = "to";
      }
      if (tk.alias !== null || tk.phonemes !== null) {
        words.push(tk);
      } else if (words.length && Array.isArray(words.at(-1)) && !words.at(-1).at(-1).whitespace) {
        tk.isHead = false;
        words.at(-1).push(tk);
      } else {
        words.push(tk.whitespace ? tk : [tk]);
      }
    });
  });
  return words.map((w) => (Array.isArray(w) && w.length === 1 ? w[0] : w));
}

function tokenContext(ctx, ps, token) {
  let vowel = ctx.futureVowel;
  if (ps) {
    for (const c of ps) {
      if (VOWELS.has(c) || CONSONANTS.has(c) || NON_QUOTE_PUNCTS.has(c)) {
        vowel = NON_QUOTE_PUNCTS.has(c) ? null : VOWELS.has(c);
        break;
      }
    }
  }
  const futureTo =
    token.text === "to" ||
    token.text === "To" ||
    (token.text === "TO" && (token.tag === "TO" || token.tag === "IN"));
  return { futureVowel: vowel, futureTo };
}

function resolveTokens(tokens) {
  const text =
    tokens
      .slice(0, -1)
      .map((t) => t.text + t.whitespace)
      .join("") + tokens.at(-1).text;
  const classes = new Set();
  for (const c of text) {
    if (SUBTOKEN_JUNKS.has(c)) continue;
    classes.add(isAlpha(c) ? 0 : isDigit(c) ? 1 : 2);
  }
  const prespace = text.includes(" ") || text.includes("/") || classes.size > 1;
  tokens.forEach((tk, i) => {
    if (tk.phonemes === null) {
      if (i === tokens.length - 1 && NON_QUOTE_PUNCTS.has(tk.text)) {
        tk.phonemes = tk.text;
        tk.rating = 3;
      } else if (Array.from(tk.text).every((c) => SUBTOKEN_JUNKS.has(c))) {
        tk.phonemes = "";
        tk.rating = 3;
      }
    } else if (i > 0) {
      tk.prespace = prespace;
    }
  });
  if (prespace) return;
  let indices = [];
  tokens.forEach((tk, i) => {
    if (tk.phonemes)
      indices.push([tk.phonemes.includes(PRIMARY) ? 1 : 0, stressWeight(tk.phonemes), i]);
  });
  if (indices.length === 2 && tokens[indices[0][2]].text.length === 1) {
    const i = indices[1][2];
    tokens[i].phonemes = applyStress(tokens[i].phonemes, -0.5);
    return;
  }
  const primaries = indices.reduce((s, [b]) => s + b, 0);
  if (indices.length < 2 || primaries <= Math.floor((indices.length + 1) / 2)) return;
  indices.sort((a, b) => a[0] - b[0] || a[1] - b[1] || a[2] - b[2]);
  indices = indices.slice(0, Math.floor(indices.length / 2));
  for (const [, , i] of indices) tokens[i].phonemes = applyStress(tokens[i].phonemes, -0.5);
}

export class MisakiG2P {
  /**
   * @param {{gold: object, silver: object}} lexicons
   * @param {(text: string) => string | null} fallback phonemes for a word
   *   the lexicon cannot say, or null.
   */
  constructor(lexicons, fallback) {
    this.lexicon = new Lexicon(lexicons);
    this.fallback = fallback;
    this.unk = "";
  }

  _fallback(tk) {
    const ps = this.fallback ? this.fallback(tk.text) : null;
    return ps ? [ps, 2] : [null, null];
  }

  /** @returns {{ phonemes: string, tokens: object[] }} */
  call(text) {
    const raw = tagTokens(tokenize(text.trimStart()), this.lexicon);
    const tokens = retokenize(raw);
    let ctx = { futureVowel: null, futureTo: false };
    for (let i = tokens.length - 1; i >= 0; i--) {
      const w = tokens[i];
      if (!Array.isArray(w)) {
        if (w.phonemes === null) [w.phonemes, w.rating] = this.lexicon.call(w, ctx);
        if (w.phonemes === null && this.fallback) [w.phonemes, w.rating] = this._fallback(w);
        ctx = tokenContext(ctx, w.phonemes, w);
        continue;
      }
      let left = 0;
      let right = w.length;
      let shouldFallback = false;
      while (left < right) {
        const span = w.slice(left, right);
        const tk = span.some((t) => t.alias !== null || t.phonemes !== null)
          ? null
          : mergeTokens(span);
        const [ps, rating] = tk === null ? [null, null] : this.lexicon.call(tk, ctx);
        if (ps !== null && ps !== undefined) {
          w[left].phonemes = ps;
          w[left].rating = rating;
          for (const x of w.slice(left + 1, right)) x.phonemes = "";
          ctx = tokenContext(ctx, ps, tk);
          right = left;
          left = 0;
        } else if (left + 1 < right) {
          left += 1;
        } else {
          right -= 1;
          const last = w[right];
          if (last.phonemes === null) {
            if (Array.from(last.text).every((c) => SUBTOKEN_JUNKS.has(c))) {
              last.phonemes = "";
              last.rating = 3;
            } else if (this.fallback) {
              shouldFallback = true;
              break;
            }
          }
          left = 0;
        }
      }
      if (shouldFallback) {
        const tk = mergeTokens(w);
        [w[0].phonemes, w[0].rating] = this._fallback(tk);
        for (let j = 1; j < w.length; j++) w[j].phonemes = "";
      } else {
        resolveTokens(w);
      }
    }
    const merged = tokens.map((t) => (Array.isArray(t) ? mergeTokens(t, this.unk) : t));
    let out = "";
    for (const tk of merged) {
      if (tk.phonemes) tk.phonemes = tk.phonemes.replaceAll("ɾ", "T").replaceAll("ʔ", "t");
      out += (tk.phonemes === null ? this.unk : tk.phonemes) + tk.whitespace;
    }
    return { phonemes: out, tokens: merged };
  }
}
