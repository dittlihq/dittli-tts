/**
 * English pack for @dittli/tts-core: Kitten TTS 2 Pico (KittenML,
 * Apache-2.0), 4 voices, 24 kHz.
 *
 *   import { DittliTTS } from "@dittli/tts-core";
 *   import "@dittli/tts-en";
 *   const tts = new DittliTTS({ language: "en", assetBase: "/tts/" });
 *   await tts.play("Hello there.", { speaker: "Eleanor" });
 *
 * Assets live under `en/` in the consumer's asset tree.
 */

import { float16ToFloat32, registerLanguagePack } from "@dittli/tts-core/internal";
import { BartG2P, KittenEnglishG2P } from "./g2p_en.js";

const PREFIX = "en/";

let _lexicon = null;
let _bart = null;
let _prepare = null;
let _g2p = null;
let _g2pVocab = null;

async function _fetch(url, signal) {
  const res = await fetch(url, signal ? { signal } : undefined);
  if (!res.ok) throw new Error(`Fetch failed (${res.status}) for ${url}`);
  return res;
}

async function _load({ assetBase, signal, onProgress }) {
  const base = assetBase.endsWith("/") ? assetBase : `${assetBase}/`;
  const [lexicon, manifest, weights] = await Promise.all([
    _fetch(`${base}${PREFIX}lexicon.json`, signal).then((r) => r.json()),
    _fetch(`${base}${PREFIX}g2p_bart.json`, signal).then((r) => r.json()),
    _fetch(`${base}${PREFIX}g2p_bart.bin`, signal).then((r) => r.arrayBuffer()),
  ]);
  onProgress?.({ asset: "cmudict", language: "en", loaded: 1, total: 1 });
  const w =
    manifest.dtype === "float16"
      ? float16ToFloat32(new Uint16Array(weights))
      : new Float32Array(weights);
  _lexicon = lexicon;
  _bart = new BartG2P(manifest, w);
  onProgress?.({ asset: "g2p_model", language: "en", loaded: 1, total: 1 });
}

/** text -> { chunks: phoneme runs }. Call `prepare()` first. */
export function graphemeToPhonemeEN(text, opts = {}) {
  if (!_lexicon) throw new Error("@dittli/tts-en: G2P used before prepare()");
  if (!_g2p || _g2pVocab !== opts.vocab) {
    if (!opts.vocab) throw new Error("@dittli/tts-en: opts.vocab is required");
    _g2p = new KittenEnglishG2P(_lexicon, _bart, opts.vocab);
    _g2pVocab = opts.vocab;
  }
  return { chunks: _g2p.chunks(text) };
}

graphemeToPhonemeEN.prepare = (opts) => {
  if (_lexicon) return Promise.resolve();
  if (!_prepare) {
    _prepare = _load(opts).catch((e) => {
      _prepare = null;
      throw e;
    });
  }
  return _prepare;
};

export const enPack = {
  language: "en",
  g2p: graphemeToPhonemeEN,
  assets: {
    metadata: `${PREFIX}metadata.json`,
    model: `${PREFIX}model.weights`,
  },
};

registerLanguagePack(enPack);
