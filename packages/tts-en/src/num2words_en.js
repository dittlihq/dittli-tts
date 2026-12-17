/**
 * English number words, output-compatible with Python num2words 0.5
 * (`lang_EN`): `cardinal`, `ordinal`, `year`, and float cardinals.
 * misaki and the upstream tts_norm call num2words; the training text went
 * through it, so wording ("and", commas, "oh-five") must match.
 */

const ONES = [
  "zero",
  "one",
  "two",
  "three",
  "four",
  "five",
  "six",
  "seven",
  "eight",
  "nine",
  "ten",
  "eleven",
  "twelve",
  "thirteen",
  "fourteen",
  "fifteen",
  "sixteen",
  "seventeen",
  "eighteen",
  "nineteen",
];
const TENS = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"];
const SCALES = [
  "",
  "thousand",
  "million",
  "billion",
  "trillion",
  "quadrillion",
  "quintillion",
  "sextillion",
  "septillion",
  "octillion",
  "nonillion",
];

function under100(n) {
  if (n < 20) return ONES[n];
  const t = TENS[Math.floor(n / 10)];
  return n % 10 ? `${t}-${ONES[n % 10]}` : t;
}

function under1000(n) {
  const h = Math.floor(n / 100);
  const r = n % 100;
  if (!h) return under100(r);
  return r ? `${ONES[h]} hundred and ${under100(r)}` : `${ONES[h]} hundred`;
}

const spellDigits = (digits) => Array.from(digits, (d) => ONES[+d]).join(" ");

/** @param {number|bigint} value integer */
export function cardinal(value) {
  let n = BigInt(value);
  if (n < 0n) return `minus ${cardinal(-n)}`;
  if (n === 0n) return "zero";
  const groups = [];
  while (n > 0n) {
    groups.push(Number(n % 1000n));
    n /= 1000n;
  }
  // past the largest scale, read the digits one by one instead of failing
  if (groups.length > SCALES.length) return spellDigits(String(BigInt(value)));
  let out = "";
  for (let i = groups.length - 1; i >= 0; i--) {
    const g = groups[i];
    if (!g) continue;
    const words = i ? `${under1000(g)} ${SCALES[i]}` : under1000(g);
    if (!out) out = words;
    else if (i === 0 && g < 100) out += ` and ${words}`;
    else out += `, ${words}`;
  }
  return out;
}

const ORDINAL_WORDS = {
  one: "first",
  two: "second",
  three: "third",
  five: "fifth",
  eight: "eighth",
  nine: "ninth",
  twelve: "twelfth",
};

export function ordinal(value) {
  const words = cardinal(value);
  const m = /^(.*?)([a-z]+)$/.exec(words);
  const [, head, last] = m;
  let ord;
  if (ORDINAL_WORDS[last]) ord = ORDINAL_WORDS[last];
  else if (last.endsWith("y")) ord = `${last.slice(0, -1)}ieth`;
  else ord = `${last}th`;
  return head + ord;
}

export function year(value) {
  const n = Number(value);
  if (n < 0) return `${year(-n)} BC`;
  const high = Math.floor(n / 100);
  const low = n % 100;
  // 00XX, X00X and >= 10000 read as cardinals.
  if (high === 0 || (high % 10 === 0 && low < 10) || high >= 100) return cardinal(n);
  const hi = cardinal(high);
  if (low === 0) return `${hi} hundred`;
  if (low < 10) return `${hi} oh-${ONES[low]}`;
  return `${hi} ${under100(low)}`;
}

/**
 * num2words(float(text)): integral values read as integers, otherwise
 * "<int> point <digit> <digit>..." using Python's shortest float repr.
 */
export function floatCardinal(text) {
  const x = Number.parseFloat(text);
  if (Number.isInteger(x)) return cardinal(BigInt(x));
  const sign = x < 0 ? "minus " : "";
  let repr = String(Math.abs(x));
  // Python would print these in exponent form too; read the input's own digits instead
  if (repr.includes("e")) repr = String(text).replace(/^[-+]/, "").replace(/^\./, "0.");
  const [int, frac = ""] = repr.split(".");
  if (!/^\d+$/.test(int) || !/^\d*$/.test(frac))
    return `${sign}${spellDigits(repr.replace(/\D/g, ""))}`;
  return `${sign}${cardinal(BigInt(int))} point ${spellDigits(frac)}`;
}
