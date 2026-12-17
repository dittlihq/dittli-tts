/**
 * Split text into synthesis chunks for streamed playback.
 *
 * `play()` synthesizes chunk n+1 while chunk n plays, so time to first
 * sound depends only on the first chunk. Synthesis cost grows
 * superlinearly with input length, which is why the first chunk is kept
 * short and later chunks are bounded too.
 *
 * Boundaries, in order of preference: sentence end, clause punctuation,
 * whitespace. Punctuation stays attached to the end of its chunk so the
 * G2P still sees it (the model renders the trailing pause).
 */

const SENTENCE_END = /[.!?…]+["'“”‘’»«)\]]*(?=\s)/g;
const CLAUSE_END = /[,;:–—]+["'“”‘’»«)\]]*(?=\s)|\s[–—-](?=\s)/g;

// Tokens that end in "." without ending a sentence. Lowercase, without
// the trailing dot. Covers the shipped languages (en, de).
const ABBREVIATIONS = new Set([
  "mr",
  "mrs",
  "ms",
  "dr",
  "prof",
  "st",
  "jr",
  "sr",
  "vs",
  "etc",
  "e.g",
  "i.e",
  "approx",
  "no",
  "fig",
  "hr",
  "fr",
  "frl",
  "nr",
  "bzw",
  "ca",
  "usw",
  "vgl",
  "z.b",
  "u.a",
  "d.h",
  "s.o",
  "s.u",
  "evtl",
  "ggf",
  "inkl",
  "zzgl",
  "abs",
  "str",
  "tel",
]);

export const DEFAULT_FIRST_CHUNK_CHARS = 60;
export const DEFAULT_MAX_CHUNK_CHARS = 200;
// Below this, a clause split is not worth the extra inference call.
const MIN_CLAUSE_CHARS = 12;

function _isAbbreviationEnd(text, dotIndex) {
  if (text[dotIndex] !== ".") return false;
  let start = dotIndex;
  while (start > 0 && !/\s/.test(text[start - 1])) start--;
  const token = text
    .slice(start, dotIndex)
    .replace(/^["'„“‚‘«»([]+/, "")
    .toLowerCase();
  if (token.length === 0) return false;
  // Single letters (initials, "z. B.") and ordinals ("am 3. Mai").
  if (/^\p{L}$/u.test(token) || /^\d+$/.test(token)) return true;
  return ABBREVIATIONS.has(token);
}

function _sentences(text) {
  const out = [];
  let start = 0;
  for (const m of text.matchAll(SENTENCE_END)) {
    const punctEnd = m.index + m[0].length;
    if (m[0].startsWith(".") && m[0].length === 1 && _isAbbreviationEnd(text, m.index)) {
      continue;
    }
    out.push(text.slice(start, punctEnd));
    start = punctEnd;
  }
  out.push(text.slice(start));
  return out.map((s) => s.trim()).filter((s) => s.length > 0);
}

/** Last boundary at or before `limit` (exclusive end index), or -1. */
function _lastBoundary(text, re, limit, minChars) {
  let best = -1;
  for (const m of text.matchAll(re)) {
    const end = m.index + m[0].length;
    if (end > limit) break;
    if (end >= minChars) best = end;
  }
  return best;
}

function _splitToLimit(text, limit) {
  const out = [];
  let rest = text;
  while (rest.length > limit) {
    let cut = _lastBoundary(rest, CLAUSE_END, limit, MIN_CLAUSE_CHARS);
    if (cut < 0) cut = _lastBoundary(rest, /\s+/g, limit, 1);
    if (cut < 0) {
      // A single token longer than the limit: take it whole rather than
      // cutting a word.
      const ws = rest.search(/\s/);
      cut = ws < 0 ? rest.length : ws;
    }
    const head = rest.slice(0, cut).trim();
    if (head) out.push(head);
    rest = rest.slice(cut).trim();
  }
  if (rest) out.push(rest);
  return out;
}

/**
 * @param {string} text
 * @param {{ firstChunkChars?: number, maxChunkChars?: number }} [opts]
 * @returns {string[]} non-empty chunks; joining them with " " restores
 *   the input modulo whitespace.
 */
export function splitText(text, opts = {}) {
  const firstLimit = opts.firstChunkChars ?? DEFAULT_FIRST_CHUNK_CHARS;
  const maxLimit = opts.maxChunkChars ?? DEFAULT_MAX_CHUNK_CHARS;
  const chunks = [];
  for (const sentence of _sentences(text)) {
    const limit = chunks.length === 0 ? firstLimit : maxLimit;
    if (sentence.length <= limit) {
      chunks.push(sentence);
      continue;
    }
    if (chunks.length === 0) {
      // Only the head of the first sentence needs to be short; the rest
      // of it may use the regular limit.
      const [head, ...tail] = _splitToLimit(sentence, firstLimit);
      chunks.push(head);
      const rest = tail.join(" ");
      if (rest) chunks.push(..._splitToLimit(rest, maxLimit));
    } else {
      chunks.push(..._splitToLimit(sentence, maxLimit));
    }
  }
  return chunks;
}
