/**
 * English text normalisation, a port of kittenml 0.9.9
 * `kittentts2_tiny/frontend/tts_norm.py` (the expansion the training
 * transcripts went through before misaki). Rule order and wording match
 * the Python source; see it for the reason behind each rule.
 */

import { cardinal, ordinal, year as yearWords } from "./num2words_en.js";

const MONTHS = [
  "January",
  "February",
  "March",
  "April",
  "May",
  "June",
  "July",
  "August",
  "September",
  "October",
  "November",
  "December",
];

const UNITS = {
  km: "kilometres",
  mi: "miles",
  cm: "centimetres",
  mm: "millimetres",
  kg: "kilograms",
  lb: "pounds",
  lbs: "pounds",
  oz: "ounces",
  ml: "millilitres",
  l: "litres",
  ft: "feet",
  in: "inches",
  hr: "hours",
  hrs: "hours",
  min: "minutes",
  mins: "minutes",
  sec: "seconds",
  secs: "seconds",
  ms: "milliseconds",
  gb: "gigabytes",
  mb: "megabytes",
  kb: "kilobytes",
  tb: "terabytes",
  hz: "hertz",
  khz: "kilohertz",
  mhz: "megahertz",
  ghz: "gigahertz",
  kw: "kilowatts",
  mph: "miles per hour",
  kph: "kilometres per hour",
};
const MAG = { k: "thousand", m: "million", b: "billion", t: "trillion" };
const FRACTIONS = {
  "1/2": "a half",
  "1/3": "a third",
  "2/3": "two thirds",
  "1/4": "a quarter",
  "3/4": "three quarters",
  "1/8": "an eighth",
};
const ABBREV = {
  mr: "Mister",
  mrs: "Missus",
  ms: "Miss",
  dr: "Doctor",
  prof: "Professor",
  rev: "Reverend",
  hon: "Honourable",
  ext: "extension",
  approx: "approximately",
  vs: "versus",
  est: "estimated",
  dept: "department",
  univ: "university",
  fig: "figure",
  eq: "equation",
  ref: "reference",
  vol: "volume",
  incl: "including",
  excl: "excluding",
  min: "minimum",
  max: "maximum",
  avg: "average",
  mt: "mount",
  ft: "fort",
  appt: "appointment",
  pp: "pages",
  jr: "Junior",
  sr: "Senior",
  inc: "Incorporated",
  ltd: "Limited",
  corp: "Corporation",
  mins: "minutes",
  hrs: "hours",
  wks: "weeks",
  yrs: "years",
};
const DAYS = {
  Mon: "Monday",
  Tue: "Tuesday",
  Tues: "Tuesday",
  Wed: "Wednesday",
  Weds: "Wednesday",
  Thu: "Thursday",
  Thur: "Thursday",
  Thurs: "Thursday",
  Fri: "Friday",
  Sat: "Saturday",
  Sun: "Sunday",
};
const MONTHS_ABBR = {
  Jan: "January",
  Feb: "February",
  Mar: "March",
  Apr: "April",
  Jun: "June",
  Jul: "July",
  Aug: "August",
  Sep: "September",
  Sept: "September",
  Oct: "October",
  Nov: "November",
  Dec: "December",
};
const SYMBOLS = {
  "%": " percent ",
  "&": " and ",
  "@": " at ",
  "+": " plus ",
  "=": " equals ",
  "×": " times ",
  "÷": " divided by ",
  "<": " less than ",
  ">": " greater than ",
  "~": " about ",
  "°": " degrees ",
  "€": " euros ",
  "£": " pounds ",
  "¥": " yen ",
  "©": " copyright ",
  "™": " trademark ",
  "§": " section ",
};
const ROMAN = {
  i: 1,
  ii: 2,
  iii: 3,
  iv: 4,
  v: 5,
  vi: 6,
  vii: 7,
  viii: 8,
  ix: 9,
  x: 10,
  xi: 11,
  xii: 12,
};
const ROMAN_CTX =
  "(?:chapter|section|part|volume|book|act|phase|appendix|world war|type|class|figure|table|step|stage)";

const int = (s) => BigInt(s || "0");
const card = (n) => cardinal(n);
const ord = (n) => ordinal(n);
const isUpper = (c) => c !== c.toLowerCase() && c === c.toUpperCase();

function year(y) {
  if ((y >= 1100n && y <= 1999n) || (y >= 2000n && y <= 2099n)) return yearWords(Number(y));
  return card(y);
}

function decimal(tok) {
  const t = tok.replaceAll(",", "");
  if (!/\d/.test(t)) return t;
  const dot = t.indexOf(".");
  if (dot >= 0) {
    const a = t.slice(0, dot);
    const b = t.slice(dot + 1);
    return `${card(int(a))} point ${Array.from(b, (d) => card(int(d))).join(" ")}`;
  }
  return card(int(t));
}

function dates(s) {
  s = s.replace(/\b(\d{4})-(\d{1,2})-(\d{1,2})\b/g, (m, y, mo, d) => {
    const [Y, M, D] = [int(y), Number(mo), Number(d)];
    if (!(M >= 1 && M <= 12 && D >= 1 && D <= 31)) return m;
    return `${MONTHS[M - 1]} ${ord(D)}, ${year(Y)}`;
  });
  s = s.replace(/\b(\d{1,2})\/(\d{1,2})\/(\d{2,4})\b/g, (m, a, b, y) => {
    const [A, B] = [Number(a), Number(b)];
    let Y = Number(y);
    if (!(A >= 1 && A <= 12 && B >= 1 && B <= 31)) return m;
    if (Y < 100) Y += Y < 50 ? 2000 : 1900;
    return `${MONTHS[A - 1]} ${ord(B)}, ${year(BigInt(Y))}`;
  });
  const re = new RegExp(`\\b(${MONTHS.join("|")})\\s+(\\d{1,2}),?\\s+(\\d{4})\\b`, "gi");
  return s.replace(re, (_m, mo, d, y) => `${mo} ${ord(int(d))}, ${year(int(y))}`);
}

function keepFinalDot(match, offset, string, out) {
  if (!match.endsWith(".")) return out;
  const rest = string.slice(offset + match.length);
  const t = rest.trim();
  if (t === "" || (/^\s/.test(rest) && isUpper(t[0]))) return `${out}.`;
  return out;
}

function times(s) {
  return s.replace(
    /\b(\d{1,2}):(\d{2})(?:\s*([ap]\.?m\.?))?/gi,
    (m, hs, ms, ap, offset, string) => {
      let h = Number(hs);
      const mi = Number(ms);
      const ampm = (ap || "").toLowerCase();
      if (h > 23 || mi > 59) return m;
      let suffix = "";
      if (ampm) suffix = ampm.startsWith("a") ? " AM" : " PM";
      else if (h === 0) {
        h = 12;
        suffix = " AM";
      }
      let spoken;
      if (mi === 0) spoken = suffix ? card(h <= 12 ? h : h - 12) : `${card(h)} o'clock`;
      else if (mi < 10) spoken = `${card(h <= 12 || !suffix ? h : h - 12)} oh ${card(mi)}`;
      else spoken = `${card(h <= 12 || !suffix ? h : h - 12)} ${card(mi)}`;
      return keepFinalDot(m, offset, string, spoken + suffix);
    },
  );
}

function bareHour(s) {
  return s.replace(/\b(\d{1,2})\s*([ap])\.?m\.?(?![a-z])/gi, (m, hs, ap, offset, string) => {
    const h = Number(hs);
    if (!(h >= 1 && h <= 12)) return m;
    return keepFinalDot(m, offset, string, `${card(h)} ${ap.toLowerCase() === "a" ? "AM" : "PM"}`);
  });
}

function phones(s) {
  return s.replace(/\b(?:\+?1[-.\s]?)?(?:\(\d{3}\)|\d{3})[-.\s]\d{3}[-.\s]?\d{0,4}\b/g, (m) => {
    const digits = m.replace(/\D/g, "");
    if (!(digits.length >= 7 && digits.length <= 11)) return m;
    const groups = [];
    let i = 0;
    if (digits.length === 11 && digits[0] === "1") {
      groups.push("one");
      i = 1;
    }
    for (const [a, b] of [
      [i, i + 3],
      [i + 3, i + 6],
      [i + 6, digits.length],
    ]) {
      if (a < digits.length) {
        groups.push(Array.from(digits.slice(a, b), (c) => card(int(c))).join(" "));
      }
    }
    return groups.filter((g) => g).join(", ");
  });
}

function money(s) {
  return s.replace(/\$\s?(\d[\d,]*(?:\.\d+)?)(?:\s?([KkMmBbTt])\b)?/g, (_m, raw, suf) => {
    const amt = raw.replaceAll(",", "");
    if (suf) {
      const [a, b = ""] = amt.split(".");
      const integral = !amt.includes(".") || /^0*$/.test(b);
      const whole = integral
        ? card(int(a))
        : `${card(int(a))} point ${Array.from(b, (d) => card(int(d))).join(" ")}`;
      return `${whole} ${MAG[suf.toLowerCase()]} dollars`;
    }
    if (amt.includes(".")) {
      const dot = amt.indexOf(".");
      const d = int(amt.slice(0, dot));
      const c = int(`${amt.slice(dot + 1)}00`.slice(0, 2));
      const dollars = `${card(d)} dollar${d === 1n ? "" : "s"}`;
      if (c) return `${dollars} and ${card(c)} cent${c === 1n ? "" : "s"}`;
      return dollars;
    }
    const n = int(amt);
    return `${card(n)} dollar${n === 1n ? "" : "s"}`;
  });
}

function magnitudes(s) {
  return s.replace(
    /\b(\d[\d,]*(?:\.\d+)?)\s*([KMBT])\b/g,
    (_m, n, u) => `${decimal(n)} ${MAG[u.toLowerCase()]}`,
  );
}

function fractions(s) {
  return s.replace(/\b(\d{1,3})\/(\d{1,3})\b/g, (m, as, bs) => {
    const [a, b] = [Number(as), Number(bs)];
    const key = `${a}/${b}`;
    if (FRACTIONS[key]) return FRACTIONS[key];
    if (b === 0) return m;
    return `${card(a)} ${ord(b)}${a !== 1 ? "s" : ""}`;
  });
}

function versions(s) {
  return s.replace(/\b(\d+)\.(\d+)\.(\d+)\b/g, (_m, a, b, c) =>
    [a, b, c].map((g) => card(int(g))).join(" point "),
  );
}

const UNIT_KEYS = Object.keys(UNITS).sort((x, y) => y.length - x.length);

function units(s) {
  const pat = new RegExp(`\\b(\\d[\\d,]*(?:\\.\\d+)?)\\s?(${UNIT_KEYS.join("|")})\\b`, "gi");
  s = s.replace(pat, (_m, n, unit) => {
    let word = UNITS[unit.toLowerCase()];
    const plain = n.replaceAll(",", "");
    if (plain === "1" || plain === "1.0")
      word = word.endsWith("s") ? word.replace(/s+$/, "") : word;
    return `${decimal(n)} ${word}`;
  });
  return s.replace(/([-−]?[\d.]+)\s?°\s?([CF])\b/g, (_m, raw, unit) => {
    const neg = raw[0] === "-" || raw[0] === "−";
    const val = decimal(neg ? raw.slice(1) : raw);
    const scale = unit.toUpperCase() === "C" ? "Celsius" : "Fahrenheit";
    return `${neg ? "minus " : ""}${val} degrees ${scale}`;
  });
}

const escapeRe = (s) => s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");

function abbrev(s) {
  s = s.replace(/\bSt\.\s+(?=[A-Z])/g, "Saint ");
  s = s.replace(/\bSt\.(?=\s*$)/g, "Street.");
  s = s.replace(/\bSt\.(?=\s*["')])/g, "Street.");
  s = s.replace(/\bSt\.(?!\s+[A-Z])/g, "Street");
  s = s.replace(/\bAve\./g, "Avenue");
  s = s.replace(/\bRd\./g, "Road");
  s = s.replace(/\bBlvd\./g, "Boulevard");
  s = s.replace(/\bNo\.\s*(?=\d)/g, "number ");
  s = s.replace(/\bNos\.\s*(?=\d)/g, "numbers ");
  for (const [k, v] of Object.entries({ ...DAYS, ...MONTHS_ABBR })) {
    s = s.replace(new RegExp(`\\b${escapeRe(k)}\\.`, "g"), v);
  }
  for (const [k, v] of Object.entries(ABBREV)) {
    s = s.replace(new RegExp(`\\b${escapeRe(k)}\\.`, "gi"), v);
  }
  return s;
}

function romans(s) {
  const re = new RegExp(`\\b(${ROMAN_CTX})\\s+([IVX]{1,4})\\b`, "gi");
  return s.replace(re, (m, ctx, num) => {
    const v = ROMAN[num.toLowerCase()];
    return v ? `${ctx} ${card(v)}` : m;
  });
}

function ordinals(s) {
  return s.replace(/\b(\d+)(?:st|nd|rd|th)\b/gi, (_m, n) => ord(int(n)));
}

function ranges(s) {
  return s.replace(
    /\b(\d+)\s?[-–—]\s?(\d+)\b/g,
    (_m, a, b) => `${card(int(a))} to ${card(int(b))}`,
  );
}

function numbers(s) {
  s = s.replace(/(?<![\p{L}\p{N}_.])[-−](\d)/gu, "minus $1");
  return s.replace(/\b\d[\d,]*(?:\.\d+)?\b/g, (tok) => {
    if (!tok.includes(",") && /^\d{4}$/.test(tok)) {
      const y = Number(tok);
      if (y >= 1100 && y <= 2099) return year(BigInt(y));
    }
    return decimal(tok);
  });
}

/** Expand `text` to spoken form. Keeps . , ! ? ; and dashes for prosody. */
export function normalize(text) {
  let s = String(text).normalize("NFKC");
  s = s
    .replaceAll("’", "'")
    .replaceAll("‘", "'")
    .replaceAll("“", '"')
    .replaceAll("”", '"')
    .replaceAll("—", " - ")
    .replaceAll("–", "-")
    .replaceAll("…", "...");
  s = s.replace(/https?:\/\/\S+|www\.\S+/g, " link ");
  s = s.replace(/\b[\w.+-]+@[\w-]+\.[\w.]+\b/g, " email address ");
  s = s.replace(/\be\.\s?g\./gi, "for example,");
  s = s.replace(/\bi\.\s?e\./gi, "that is,");
  s = s.replace(/\betc\./gi, "etcetera");
  s = s.replace(/\bvs\.?\b/gi, "versus");
  s = dates(s);
  s = times(s);
  s = bareHour(s);
  s = phones(s);
  s = money(s);
  s = versions(s);
  s = fractions(s);
  s = magnitudes(s);
  s = units(s);
  s = abbrev(s);
  s = romans(s);
  s = ordinals(s);
  s = ranges(s);
  for (const [k, v] of Object.entries(SYMBOLS)) s = s.replaceAll(k, v);
  s = numbers(s);
  s = s.replaceAll(":", ",");
  s = s.replace(/[_*`^|\\/[\]{}<>]/g, " ");
  s = s.replace(/\s+([.,!?;])/g, "$1");
  s = s.replace(/([.,!?;])(?=[^\s"',.!?;])/g, "$1 ");
  s = s.replace(/\s{2,}/g, " ").trim();
  return s;
}
