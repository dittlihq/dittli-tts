/**
 * Custom pronunciations: whole-word text replacements applied before the
 * language pack's G2P. Values are written in the language's own spelling
 * ("PAW" -> "Pa"), so they go through normalization and G2P like any text.
 */

const compiled = new WeakMap();

function escapeRegExp(s) {
  return s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

function compile(entries) {
  const keys = Object.keys(entries).filter((k) => k.trim() !== "");
  if (keys.length === 0) return null;
  keys.sort((a, b) => b.length - a.length);
  const map = new Map(keys.map((k) => [k.toLowerCase(), entries[k]]));
  const re = new RegExp(
    `(?<![\\p{L}\\p{N}])(?:${keys.map(escapeRegExp).join("|")})(?![\\p{L}\\p{N}])`,
    "giu",
  );
  return { re, map };
}

/**
 * Replace whole-word (or whole-phrase) occurrences of each key, ignoring
 * case; longer keys win. `entries` is `{ [word]: replacement }`.
 */
export function applyLexicon(text, entries) {
  if (!entries) return text;
  let c = compiled.get(entries);
  if (c === undefined) {
    c = compile(entries);
    compiled.set(entries, c);
  }
  if (!c) return text;
  return text.replace(c.re, (m) => c.map.get(m.toLowerCase()) ?? m);
}
