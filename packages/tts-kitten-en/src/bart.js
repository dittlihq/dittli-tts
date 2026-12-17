/**
 * Greedy decoding for the character-level BART English G2P
 * (PeterReid/graphemes_to_phonemes_en_us, Apache-2.0, as shipped in
 * KittenML/kitten-tts-2-pico/g2p). Plain JS: the model is ~0.75 M
 * params, one encoder and one decoder layer, so a second ORT session is
 * not worth its startup cost.
 *
 * Matches HF `BartForConditionalGeneration.generate(num_beams=1,
 * do_sample=False, max_length=max_position_embeddings)`: post-LN layers,
 * learned positions offset by 2, exact GELU, EOS forced at max length.
 */

function erf(x) {
  // Taylor series; in double precision it stays within ~1e-10 for |x| <= 4,
  // and 1 - erf(4) is below float32 resolution.
  if (x > 4) return 1;
  if (x < -4) return -1;
  const x2 = x * x;
  let term = x;
  let sum = x;
  for (let n = 1; n < 80; n++) {
    term *= -x2 / n;
    const add = term / (2 * n + 1);
    sum += add;
    if (Math.abs(add) < 1e-17) break;
  }
  return (2 / Math.sqrt(Math.PI)) * sum;
}

const gelu = (x) => 0.5 * x * (1 + erf(x / Math.SQRT2));

/** y[n, out] = x[n, in] @ W[out, in]^T + b */
function linear(x, n, inDim, W, b, outDim) {
  const y = new Float32Array(n * outDim);
  for (let r = 0; r < n; r++) {
    const xo = r * inDim;
    for (let o = 0; o < outDim; o++) {
      let s = b ? b[o] : 0;
      const wo = o * inDim;
      for (let i = 0; i < inDim; i++) s += x[xo + i] * W[wo + i];
      y[r * outDim + o] = s;
    }
  }
  return y;
}

function layerNorm(x, n, d, g, b, eps = 1e-5) {
  const y = new Float32Array(n * d);
  for (let r = 0; r < n; r++) {
    let mean = 0;
    for (let i = 0; i < d; i++) mean += x[r * d + i];
    mean /= d;
    let v = 0;
    for (let i = 0; i < d; i++) v += (x[r * d + i] - mean) ** 2;
    const inv = 1 / Math.sqrt(v / d + eps);
    for (let i = 0; i < d; i++) y[r * d + i] = (x[r * d + i] - mean) * inv * g[i] + b[i];
  }
  return y;
}

function add(a, b) {
  const y = new Float32Array(a.length);
  for (let i = 0; i < a.length; i++) y[i] = a[i] + b[i];
  return y;
}

export class BartG2P {
  /**
   * @param {object} manifest g2p_bart.json: { config, tensors: {name: {shape, offset}} }
   * @param {Float32Array} weights g2p_bart.bin
   */
  constructor(manifest, weights) {
    const c = manifest.config;
    this.d = c.d_model;
    this.maxLen = c.max_position_embeddings;
    this.encHeads = c.encoder_attention_heads;
    this.decHeads = c.decoder_attention_heads;
    this.encLayers = c.encoder_layers;
    this.decLayers = c.decoder_layers;
    this.bos = c.bos_token_id;
    this.eos = c.eos_token_id;
    this.start = c.decoder_start_token_id;
    if (c.scale_embedding) throw new Error("BartG2P: scale_embedding unsupported");
    if (c.activation_function !== "gelu") throw new Error("BartG2P: gelu only");
    this._w = (name) => {
      const t = manifest.tensors[name];
      if (!t) throw new Error(`BartG2P: missing tensor ${name}`);
      const size = t.shape.reduce((a, b) => a * b, 1);
      return weights.subarray(t.offset, t.offset + size);
    };
    // Both alphabets open with four placeholders for <pad> <s> </s> <unk>.
    this.g2i = new Map();
    for (let i = 4; i < c.grapheme_chars.length; i++) this.g2i.set(c.grapheme_chars[i], i);
    this.i2p = new Map();
    const pchars = Array.from(c.phoneme_chars);
    for (let i = 4; i < pchars.length; i++) this.i2p.set(i, pchars[i]);
    this.vocab = this._w("model.shared.weight").length / this.d;
    this._memo = new Map();
  }

  hasGrapheme(ch) {
    return this.g2i.has(ch);
  }

  _embed(ids, prefix) {
    const d = this.d;
    const E = this._w("model.shared.weight");
    const P = this._w(`${prefix}.embed_positions.weight`);
    const x = new Float32Array(ids.length * d);
    for (let t = 0; t < ids.length; t++) {
      for (let i = 0; i < d; i++) x[t * d + i] = E[ids[t] * d + i] + P[(t + 2) * d + i];
    }
    return layerNorm(
      x,
      ids.length,
      d,
      this._w(`${prefix}.layernorm_embedding.weight`),
      this._w(`${prefix}.layernorm_embedding.bias`),
    );
  }

  _attn(p, x, nq, kv, nk, heads, causal) {
    const d = this.d;
    const hd = d / heads;
    const scale = hd ** -0.5;
    const q = linear(x, nq, d, this._w(`${p}.q_proj.weight`), this._w(`${p}.q_proj.bias`), d);
    const k = linear(kv, nk, d, this._w(`${p}.k_proj.weight`), this._w(`${p}.k_proj.bias`), d);
    const v = linear(kv, nk, d, this._w(`${p}.v_proj.weight`), this._w(`${p}.v_proj.bias`), d);
    const out = new Float32Array(nq * d);
    const scores = new Float32Array(nk);
    for (let h = 0; h < heads; h++) {
      const o = h * hd;
      for (let i = 0; i < nq; i++) {
        const lim = causal ? i + 1 : nk;
        let max = Number.NEGATIVE_INFINITY;
        for (let j = 0; j < lim; j++) {
          let s = 0;
          for (let e = 0; e < hd; e++) s += q[i * d + o + e] * scale * k[j * d + o + e];
          scores[j] = s;
          if (s > max) max = s;
        }
        let sum = 0;
        for (let j = 0; j < lim; j++) {
          scores[j] = Math.exp(scores[j] - max);
          sum += scores[j];
        }
        for (let j = 0; j < lim; j++) {
          const a = scores[j] / sum;
          for (let e = 0; e < hd; e++) out[i * d + o + e] += a * v[j * d + o + e];
        }
      }
    }
    return linear(out, nq, d, this._w(`${p}.out_proj.weight`), this._w(`${p}.out_proj.bias`), d);
  }

  _ffn(p, x, n) {
    const d = this.d;
    const W1 = this._w(`${p}.fc1.weight`);
    const ff = W1.length / d;
    const h = linear(x, n, d, W1, this._w(`${p}.fc1.bias`), ff);
    for (let i = 0; i < h.length; i++) h[i] = gelu(h[i]);
    return linear(h, n, ff, this._w(`${p}.fc2.weight`), this._w(`${p}.fc2.bias`), d);
  }

  _ln(p, x, n) {
    return layerNorm(x, n, this.d, this._w(`${p}.weight`), this._w(`${p}.bias`));
  }

  _encode(ids) {
    const n = ids.length;
    let x = this._embed(ids, "model.encoder");
    for (let l = 0; l < this.encLayers; l++) {
      const p = `model.encoder.layers.${l}`;
      x = this._ln(
        `${p}.self_attn_layer_norm`,
        add(x, this._attn(`${p}.self_attn`, x, n, x, n, this.encHeads, false)),
        n,
      );
      x = this._ln(`${p}.final_layer_norm`, add(x, this._ffn(p, x, n)), n);
    }
    return x;
  }

  _nextToken(enc, nEnc, dec) {
    const n = dec.length;
    let x = this._embed(dec, "model.decoder");
    for (let l = 0; l < this.decLayers; l++) {
      const p = `model.decoder.layers.${l}`;
      x = this._ln(
        `${p}.self_attn_layer_norm`,
        add(x, this._attn(`${p}.self_attn`, x, n, x, n, this.decHeads, true)),
        n,
      );
      x = this._ln(
        `${p}.encoder_attn_layer_norm`,
        add(x, this._attn(`${p}.encoder_attn`, x, n, enc, nEnc, this.decHeads, false)),
        n,
      );
      x = this._ln(`${p}.final_layer_norm`, add(x, this._ffn(p, x, n)), n);
    }
    const d = this.d;
    const E = this._w("model.shared.weight");
    const bias = this._w("final_logits_bias");
    const last = (n - 1) * d;
    let best = -1;
    let bestScore = Number.NEGATIVE_INFINITY;
    for (let t = 0; t < this.vocab; t++) {
      let s = bias[t];
      for (let i = 0; i < d; i++) s += x[last + i] * E[t * d + i];
      if (s > bestScore) {
        bestScore = s;
        best = t;
      }
    }
    return best;
  }

  /** One word of graphemes from the model alphabet -> misaki phonemes. */
  predict(word) {
    const hit = this._memo.get(word);
    if (hit !== undefined) return hit;
    const chars = Array.from(word);
    const step = this.maxLen - 2;
    let out = "";
    for (let i = 0; i < chars.length; i += step) {
      const ids = [this.bos, ...chars.slice(i, i + step).map((ch) => this.g2i.get(ch)), this.eos];
      const enc = this._encode(ids);
      const dec = [this.start];
      while (dec.length < this.maxLen) {
        const next =
          dec.length === this.maxLen - 1 ? this.eos : this._nextToken(enc, ids.length, dec);
        dec.push(next);
        if (next === this.eos) break;
      }
      for (const t of dec) out += this.i2p.get(t) ?? "";
    }
    // The substitution misaki applies to its own lexicon output.
    out = out.replaceAll("ɾ", "T").replaceAll("ʔ", "t");
    this._memo.set(word, out);
    return out;
  }
}
