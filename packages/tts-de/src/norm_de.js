/**
 * German text normalization shared by both G2P generations: initialisms,
 * abbreviations, numbers. Mirrors dittli_tts/text/initialisms.py and
 * dittli_tts/text/german_utils/. The abbreviation table comes from
 * g2p_de_rules.json (scripts/gen_de_rules.py).
 */

import _RULES_DATA from "./g2p_de_rules.json" with { type: "json" };

const ABBREVIATIONS = _RULES_DATA.abbreviations;

// ---------------------------------------------------------------------------
// Number normalization (port of dittli_tts/text/german_utils/number_norm.py).
// ---------------------------------------------------------------------------

const _ONES = ["null", "eins", "zwei", "drei", "vier", "fünf", "sechs", "sieben", "acht", "neun"];
const _TEENS = {
  10: "zehn",
  11: "elf",
  12: "zwölf",
  13: "dreizehn",
  14: "vierzehn",
  15: "fünfzehn",
  16: "sechzehn",
  17: "siebzehn",
  18: "achtzehn",
  19: "neunzehn",
};
const _TENS = {
  20: "zwanzig",
  30: "dreißig",
  40: "vierzig",
  50: "fünfzig",
  60: "sechzig",
  70: "siebzig",
  80: "achtzig",
  90: "neunzig",
};

function _underHundred(n) {
  if (n < 10) return _ONES[n];
  if (_TEENS[n] !== undefined) return _TEENS[n];
  const tens = Math.floor(n / 10) * 10;
  const ones = n % 10;
  if (ones === 0) return _TENS[tens];
  const onesWord = ones === 1 ? "ein" : _ONES[ones];
  return `${onesWord}und${_TENS[tens]}`;
}

function _underThousand(n) {
  if (n < 100) return _underHundred(n);
  const hundreds = Math.floor(n / 100);
  const rest = n % 100;
  const head = hundreds === 1 ? "ein" : _ONES[hundreds];
  return rest === 0 ? `${head}hundert` : `${head}hundert${_underHundred(rest)}`;
}

function _underMillion(n) {
  if (n < 1000) return _underThousand(n);
  const thousands = Math.floor(n / 1000);
  const rest = n % 1000;
  const head = thousands === 1 ? "ein" : _underThousand(thousands);
  return rest === 0 ? `${head}tausend` : `${head}tausend${_underThousand(rest)}`;
}

export function numberToWords(n) {
  if (n < 0) return `minus ${numberToWords(-n)}`;
  if (n < 1_000_000) return _underMillion(n);
  if (n < 1_000_000_000) {
    const millions = Math.floor(n / 1_000_000);
    const rest = n % 1_000_000;
    const m = millions === 1 ? "eine Million" : `${_underMillion(millions)} Millionen`;
    return rest === 0 ? m : `${m} ${_underMillion(rest)}`;
  }
  const billions = Math.floor(n / 1_000_000_000);
  const rest = n % 1_000_000_000;
  const b = billions === 1 ? "eine Milliarde" : `${_underMillion(billions)} Milliarden`;
  return rest === 0 ? b : `${b} ${_underMillion(rest)}`;
}

export function normalizeNumbers(text) {
  return text.replace(/-?\d+/g, (m) => numberToWords(parseInt(m, 10)));
}

export function expandAbbreviations(text) {
  for (const [pattern, expansion] of ABBREVIATIONS) {
    text = text.replace(new RegExp(pattern, "g"), expansion);
  }
  return text;
}

// Initialism expansion — mirrors dittli_tts/text/initialisms.py (DE table).
// Runs of >=2 uppercase letters are spelled out as German letter-name words so
// "TV" becomes "te vau" instead of the silent consonant pair ['t', 'f'].
const _DE_LETTER_NAMES = {
  A: "a",
  B: "be",
  C: "ze",
  D: "de",
  E: "e",
  F: "ef",
  G: "ge",
  H: "ha",
  I: "i",
  J: "jot",
  K: "ka",
  L: "el",
  M: "em",
  N: "en",
  O: "o",
  P: "pe",
  Q: "ku",
  R: "er",
  S: "es",
  T: "te",
  U: "u",
  V: "vau",
  W: "we",
  X: "iks",
  Y: "ypsilon",
  Z: "zet",
  Ä: "ä",
  Ö: "ö",
  Ü: "ü",
};

export function expandInitialisms(text) {
  return text.replace(/[A-ZÄÖÜ]{2,}/g, (run) => {
    const spelled = Array.from(run, (ch) => _DE_LETTER_NAMES[ch] ?? ch).join(" ");
    return ` ${spelled} `;
  });
}

export function normalizeText(text) {
  return normalizeNumbers(expandAbbreviations(expandInitialisms(text)));
}
