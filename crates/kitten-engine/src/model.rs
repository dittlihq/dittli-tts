//! Kitten TTS 2 Pico forward pass: tokens + style `[256]` + speed -> 24 kHz waveform and durations.
//! Mirrors kittenml's `TorchModel` (PL-BERT ALBERT, text encoder, prosody predictor, iSTFTNet decoder).

use crate::ops::*;
use crate::par::{par_for, Shared};
use crate::simd::{cos_cycles, F4};
use crate::weights::Weights;

const HID: usize = 192;
const STY: usize = 128;
const ALB_EMB: usize = 128;
const ALB_HID: usize = 384;
const ALB_HEADS: usize = 6;
const ALB_FF: usize = 1024;
const ALB_LAYERS: usize = 12;
const MAX_DUR: usize = 50;
const N_FFT: usize = 20;
const HOP: usize = 5;
const UP: usize = 300; // product of upsample rates times hop: samples per F0 frame
const SR: f32 = 24000.0;
const HARMONICS: usize = 9;

pub type Trace<'a> = &'a mut dyn FnMut(&str, &[f32]);

/// Gaussian noise for the harmonic source; `None` means silent (the reference dumps' mode).
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Rng {
        Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
    }
    fn next_u32(&mut self) -> u32 {
        // xorshift64*
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        (self.0.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 32) as u32
    }
    pub fn normal(&mut self) -> f32 {
        let u1 = (self.next_u32() as f32 + 1.0) / 4_294_967_296.0;
        let u2 = self.next_u32() as f32 / 4_294_967_296.0;
        (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos()
    }
}

pub struct Model {
    pub w: Weights,
}

pub struct Output {
    pub wav: Vec<f32>,
    pub durations: Vec<u32>,
}

impl Model {
    pub fn new(w: Weights) -> Model {
        Model { w }
    }

    fn p(&self, name: &str) -> &[f32] {
        &self.w.get(name).data
    }

    fn lstm(&self, prefix: &str, x: &[f32], t: usize, n_in: usize) -> Vec<f32> {
        let d = |s: &str| LstmDir {
            w_ih: self.p(&format!("{prefix}.weight_ih_l0{s}")),
            w_hh: self.p(&format!("{prefix}.weight_hh_l0{s}")),
            b_ih: self.p(&format!("{prefix}.bias_ih_l0{s}")),
            b_hh: self.p(&format!("{prefix}.bias_hh_l0{s}")),
        };
        bilstm(x, t, n_in, HID / 2, d(""), d("_reverse"))
    }

    fn lin(&self, prefix: &str, x: &[f32], t: usize, n_in: usize, n_out: usize) -> Vec<f32> {
        let b = format!("{prefix}.bias");
        let bias = if self.w.has(&b) {
            Some(self.p(&b))
        } else {
            None
        };
        linear(x, t, self.p(&format!("{prefix}.weight")), bias, n_in, n_out)
    }

    #[allow(clippy::too_many_arguments)]
    fn conv(
        &self,
        prefix: &str,
        x: &[f32],
        cin: usize,
        l: usize,
        cout: usize,
        k: usize,
        stride: usize,
        pad: usize,
        dil: usize,
    ) -> (Vec<f32>, usize) {
        let b = format!("{prefix}.bias");
        let bias = if self.w.has(&b) {
            Some(self.p(&b))
        } else {
            None
        };
        conv1d(
            x,
            cin,
            l,
            self.p(&format!("{prefix}.weight")),
            bias,
            cout,
            k,
            stride,
            pad,
            dil,
        )
    }

    fn text_encoder(&self, tokens: &[usize]) -> Vec<f32> {
        let t = tokens.len();
        let emb = self.p("text_encoder.embedding.weight");
        let mut x = vec![0f32; HID * t];
        for (ti, &id) in tokens.iter().enumerate() {
            for c in 0..HID {
                x[c * t + ti] = emb[id * HID + c];
            }
        }
        for i in 0..2 {
            let (mut y, _) = self.conv(
                &format!("text_encoder.cnn.{i}.0"),
                &x,
                HID,
                t,
                HID,
                5,
                1,
                2,
                1,
            );
            layer_norm_channels(
                &mut y,
                HID,
                t,
                self.p(&format!("text_encoder.cnn.{i}.1.gamma")),
                self.p(&format!("text_encoder.cnn.{i}.1.beta")),
                1e-5,
            );
            leaky_relu(&mut y, 0.2);
            x = y;
        }
        let seq = transpose(&x, HID, t);
        let y = self.lstm("text_encoder.lstm", &seq, t, HID);
        transpose(&y, t, HID) // [HID][T]
    }

    fn albert(&self, tokens: &[usize], trace: Trace) -> Vec<f32> {
        let t = tokens.len();
        let pre = "bert.embeddings";
        let (we, pe, te) = (
            self.p(&format!("{pre}.word_embeddings.weight")),
            self.p(&format!("{pre}.position_embeddings.weight")),
            self.p(&format!("{pre}.token_type_embeddings.weight")),
        );
        let mut e = vec![0f32; t * ALB_EMB];
        for (ti, &id) in tokens.iter().enumerate() {
            for c in 0..ALB_EMB {
                e[ti * ALB_EMB + c] = we[id * ALB_EMB + c] + pe[ti * ALB_EMB + c] + te[c];
            }
        }
        layer_norm_rows(
            &mut e,
            ALB_EMB,
            Some(self.p(&format!("{pre}.LayerNorm.weight"))),
            Some(self.p(&format!("{pre}.LayerNorm.bias"))),
            1e-12,
        );
        trace("bert_emb", &e);
        let mut h = self.lin(
            "bert.encoder.embedding_hidden_mapping_in",
            &e,
            t,
            ALB_EMB,
            ALB_HID,
        );
        let l = "bert.encoder.albert_layer_groups.0.albert_layers.0";
        let dh = ALB_HID / ALB_HEADS;
        let scale = 1.0 / (dh as f32).sqrt();
        for _ in 0..ALB_LAYERS {
            let q = self.lin(&format!("{l}.attention.query"), &h, t, ALB_HID, ALB_HID);
            let k = self.lin(&format!("{l}.attention.key"), &h, t, ALB_HID, ALB_HID);
            let v = self.lin(&format!("{l}.attention.value"), &h, t, ALB_HID, ALB_HID);
            let mut ctx = vec![0f32; t * ALB_HID];
            let cs = Shared::new(&mut ctx);
            // one item per head and block of 8 queries
            let qb = t.div_ceil(8);
            par_for(ALB_HEADS * qb, &|item| {
                let (hd, blk) = (item / qb, item % qb);
                let o = hd * dh;
                let mut scores = vec![0f32; t];
                for i in blk * 8..((blk + 1) * 8).min(t) {
                    let qi = &q[i * ALB_HID + o..i * ALB_HID + o + dh];
                    let mut mx = f32::NEG_INFINITY;
                    for j in 0..t {
                        scores[j] = dot(qi, &k[j * ALB_HID + o..j * ALB_HID + o + dh]) * scale;
                        mx = mx.max(scores[j]);
                    }
                    let mut sum = 0f32;
                    for s in scores.iter_mut() {
                        *s = (*s - mx).exp();
                        sum += *s;
                    }
                    // SAFETY: query i of head hd belongs to this item alone
                    let c = unsafe { cs.slice(i * ALB_HID + o, dh) };
                    for j in 0..t {
                        let p = scores[j] / sum;
                        let vj = &v[j * ALB_HID + o..j * ALB_HID + o + dh];
                        for (cv, vv) in c.iter_mut().zip(vj) {
                            *cv += p * vv;
                        }
                    }
                }
            });
            let mut a = self.lin(&format!("{l}.attention.dense"), &ctx, t, ALB_HID, ALB_HID);
            for (av, hv) in a.iter_mut().zip(&h) {
                *av += hv;
            }
            layer_norm_rows(
                &mut a,
                ALB_HID,
                Some(self.p(&format!("{l}.attention.LayerNorm.weight"))),
                Some(self.p(&format!("{l}.attention.LayerNorm.bias"))),
                1e-12,
            );
            let mut f = self.lin(&format!("{l}.ffn"), &a, t, ALB_HID, ALB_FF);
            for v in f.iter_mut() {
                *v = gelu_new(*v);
            }
            let mut o = self.lin(&format!("{l}.ffn_output"), &f, t, ALB_FF, ALB_HID);
            for (ov, av) in o.iter_mut().zip(&a) {
                *ov += av;
            }
            layer_norm_rows(
                &mut o,
                ALB_HID,
                Some(self.p(&format!("{l}.full_layer_layer_norm.weight"))),
                Some(self.p(&format!("{l}.full_layer_layer_norm.bias"))),
                1e-12,
            );
            h = o;
        }
        h // [T][384]
    }

    /// `[T][HID]` + style -> `[T][HID + STY]`.
    fn cat_style(x: &[f32], t: usize, c: usize, s: &[f32]) -> Vec<f32> {
        let mut y = Vec::with_capacity(t * (c + STY));
        for ti in 0..t {
            y.extend_from_slice(&x[ti * c..(ti + 1) * c]);
            y.extend_from_slice(s);
        }
        y
    }

    fn duration_encoder(&self, d_en: &[f32], t: usize, sp: &[f32]) -> Vec<f32> {
        let mut x = Self::cat_style(d_en, t, HID, sp);
        for i in 0..2 {
            let mut y = self.lstm(
                &format!("predictor.text_encoder.lstms.{}", 2 * i),
                &x,
                t,
                HID + STY,
            );
            let gb = self.lin(
                &format!("predictor.text_encoder.lstms.{}.fc", 2 * i + 1),
                sp,
                1,
                STY,
                2 * HID,
            );
            layer_norm_rows(&mut y, HID, None, None, 1e-5);
            for row in y.chunks_exact_mut(HID) {
                for c in 0..HID {
                    row[c] = (1.0 + gb[c]) * row[c] + gb[HID + c];
                }
            }
            x = Self::cat_style(&y, t, HID, sp);
        }
        x // [T][320]
    }

    /// AdainResBlk1d on `[cin][l]`.
    #[allow(clippy::too_many_arguments)]
    fn adain_resblk(
        &self,
        pre: &str,
        x: &[f32],
        cin: usize,
        cout: usize,
        l: usize,
        upsample: bool,
        s: &[f32],
    ) -> (Vec<f32>, usize) {
        let affine = self.w.has(&format!("{pre}.norm1.norm.weight"));
        let aff = |n: &str| {
            if affine {
                Some((
                    self.p(&format!("{pre}.{n}.norm.weight")),
                    self.p(&format!("{pre}.{n}.norm.bias")),
                ))
            } else {
                None
            }
        };
        let mut r = x.to_vec();
        let gb1 = self.lin(&format!("{pre}.norm1.fc"), s, 1, STY, 2 * cin);
        adain(&mut r, cin, l, &gb1, aff("norm1"));
        leaky_relu(&mut r, 0.2);
        let mut lo = l;
        if upsample {
            let (y, l2) = conv_transpose1d(
                &r,
                cin,
                l,
                self.p(&format!("{pre}.pool.weight")),
                Some(self.p(&format!("{pre}.pool.bias"))),
                cin,
                3,
                2,
                1,
                1,
                cin,
            );
            r = y;
            lo = l2;
        }
        let (mut r, _) = self.conv(&format!("{pre}.conv1"), &r, cin, lo, cout, 3, 1, 1, 1);
        let gb2 = self.lin(&format!("{pre}.norm2.fc"), s, 1, STY, 2 * cout);
        adain(&mut r, cout, lo, &gb2, aff("norm2"));
        leaky_relu(&mut r, 0.2);
        let (mut r, _) = self.conv(&format!("{pre}.conv2"), &r, cout, lo, cout, 3, 1, 1, 1);
        let mut sc = if upsample {
            let mut u = vec![0f32; cin * lo];
            for c in 0..cin {
                for j in 0..lo {
                    u[c * lo + j] = x[c * l + j / 2];
                }
            }
            u
        } else {
            x.to_vec()
        };
        if cin != cout {
            sc = self
                .conv(&format!("{pre}.conv1x1"), &sc, cin, lo, cout, 1, 1, 0, 1)
                .0;
        }
        let k = std::f32::consts::FRAC_1_SQRT_2;
        for (rv, sv) in r.iter_mut().zip(&sc) {
            *rv = (*rv + sv) * k;
        }
        (r, lo)
    }

    /// AdaINResBlock1 (Snake activations, dilations 1, 3, 5) on `[c][l]`, in place.
    fn adain_resblock1(&self, pre: &str, x: &mut [f32], c: usize, l: usize, k: usize, s: &[f32]) {
        for (j, d) in [1usize, 3, 5].into_iter().enumerate() {
            let mut xt = x.to_vec();
            for (n, conv, dil) in [("1", "convs1", d), ("2", "convs2", 1)] {
                let gb = self.lin(&format!("{pre}.adain{n}.{j}.fc"), s, 1, STY, 2 * c);
                adain(
                    &mut xt,
                    c,
                    l,
                    &gb,
                    Some((
                        self.p(&format!("{pre}.adain{n}.{j}.norm.weight")),
                        self.p(&format!("{pre}.adain{n}.{j}.norm.bias")),
                    )),
                );
                snake(&mut xt, c, l, self.p(&format!("{pre}.alpha{n}.{j}")));
                xt = self
                    .conv(
                        &format!("{pre}.{conv}.{j}"),
                        &xt,
                        c,
                        l,
                        c,
                        k,
                        1,
                        dil * (k - 1) / 2,
                        dil,
                    )
                    .0;
            }
            for (xv, tv) in x.iter_mut().zip(&xt) {
                *xv += tv;
            }
        }
    }

    fn hann() -> [f32; N_FFT] {
        let mut w = [0f32; N_FFT];
        for (n, v) in w.iter_mut().enumerate() {
            *v = 0.5 - 0.5 * (std::f64::consts::TAU * n as f64 / N_FFT as f64).cos() as f32;
        }
        w
    }

    /// Harmonic-plus-noise source from the F0 curve, then its STFT: `[22][L/HOP + 1]`.
    fn harmonic_source(
        &self,
        f0: &[f32],
        rng: Option<&mut Rng>,
    ) -> (Vec<f32>, Vec<f32>, usize) {
        let nf = f0.len();
        let n = nf * UP;
        // Per-frame phase increment of each harmonic. The reference's linear down/up resampling of
        // the phase reduces to a piecewise-linear phase between frame centres (its random initial
        // phase falls outside the sampled points). Phases are kept in cycles, in f64 across frames.
        const HP: usize = 12; // harmonics padded to whole vectors
        let mut base = vec![0f32; nf * HP];
        let mut delta = vec![0f32; nf * HP];
        let mut acc = [0f64; HARMONICS];
        let mut cum = vec![0f64; nf * HARMONICS];
        for k in 0..nf {
            for h in 0..HARMONICS {
                acc[h] += ((f0[k] * (h + 1) as f32 / SR).rem_euclid(1.0)) as f64;
                cum[k * HARMONICS + h] = acc[h] * UP as f64;
            }
        }
        for k in 0..nf {
            let k1 = (k + 1).min(nf - 1);
            for h in 0..HARMONICS {
                let c0 = cum[k * HARMONICS + h];
                base[k * HP + h] = (c0 - c0.floor()) as f32 - 0.25; // sin(2 pi x) = cos(2 pi (x - 1/4))
                delta[k * HP + h] = (cum[k1 * HARMONICS + h] - c0) as f32;
            }
        }
        let lw = self.p("decoder.generator.m_source.l_linear.weight");
        let lb = self.p("decoder.generator.m_source.l_linear.bias")[0];
        let mut wpad = [0f32; HP];
        for h in 0..HARMONICS {
            wpad[h] = lw[h] * 0.1;
        }
        let wv = [
            F4::load(&wpad[0..]),
            F4::load(&wpad[4..]),
            F4::load(&wpad[8..]),
        ];
        // the per-harmonic Gaussian noise passes through l_linear as one Gaussian
        let wnorm = lw[..HARMONICS].iter().map(|v| v * v).sum::<f32>().sqrt();
        // noise first: one sequential stream, so the result does not depend on the thread count
        let mut src = vec![0f32; n];
        if let Some(r) = rng {
            for (i, v) in src.iter_mut().enumerate() {
                let voiced = f0[i / UP] > 10.0;
                *v = r.normal() * wnorm * if voiced { 0.003 } else { 0.1 / 3.0 };
            }
        }
        const BLOCK: usize = 4096;
        let ss = Shared::new(&mut src);
        par_for(n.div_ceil(BLOCK), &|blk| {
            let a = blk * BLOCK;
            // SAFETY: this block of samples belongs to this item alone
            let out = unsafe { ss.slice(a, BLOCK.min(n - a)) };
            for (o, v) in out.iter_mut().enumerate() {
                let i = a + o;
                let pos = ((i as f32 + 0.5) / UP as f32 - 0.5).max(0.0);
                let i0 = (pos as usize).min(nf - 1);
                let lam = F4::splat(pos - i0 as f32);
                let mut s = lb + *v;
                if f0[i / UP] > 10.0 {
                    let mut sum = F4::splat(0.0);
                    for q in 0..3 {
                        let o = i0 * HP + 4 * q;
                        let r = F4::load(&base[o..]).mul_add(lam, F4::load(&delta[o..]));
                        sum = sum.mul_add(wv[q], cos_cycles(r));
                    }
                    s += sum.hsum();
                }
                *v = s.tanh();
            }
        });
        // STFT, center=True with reflect padding
        let pad = N_FFT / 2;
        let frames = n / HOP + 1;
        let win = Self::hann();
        let bins = N_FFT / 2 + 1;
        let mut cs = [[0f32; N_FFT]; N_FFT / 2 + 1];
        let mut sn = [[0f32; N_FFT]; N_FFT / 2 + 1];
        for k in 0..bins {
            for m in 0..N_FFT {
                let a = std::f64::consts::TAU * ((k * m) % N_FFT) as f64 / N_FFT as f64;
                cs[k][m] = a.cos() as f32 * win[m];
                sn[k][m] = -(a.sin() as f32) * win[m];
            }
        }
        let mut har = vec![0f32; 2 * bins * frames];
        let mut buf = [0f32; N_FFT];
        for f in 0..frames {
            for (m, b) in buf.iter_mut().enumerate() {
                let j = (f * HOP + m) as isize - pad as isize;
                let j = if j < 0 {
                    -j
                } else if j >= n as isize {
                    2 * (n as isize - 1) - j
                } else {
                    j
                };
                *b = src[j as usize];
            }
            for k in 0..bins {
                let re = dot(&cs[k], &buf);
                let im = if k == 0 || k == bins - 1 {
                    0.0
                } else {
                    dot(&sn[k], &buf)
                };
                har[k * frames + f] = (re * re + im * im).sqrt();
                har[(bins + k) * frames + f] = im.atan2(re);
            }
        }
        (src, har, frames)
    }

    fn istft(spec: &[f32], frames: usize) -> Vec<f32> {
        let bins = N_FFT / 2 + 1;
        let win = Self::hann();
        let full = (frames - 1) * HOP + N_FFT;
        let mut ola = vec![0f32; full];
        let mut env = vec![0f32; full];
        let mut cs = [[0f32; N_FFT]; N_FFT / 2 + 1];
        let mut sn = [[0f32; N_FFT]; N_FFT / 2 + 1];
        for k in 0..bins {
            let wk = if k == 0 || k == bins - 1 { 1.0 } else { 2.0 };
            for m in 0..N_FFT {
                let a = std::f64::consts::TAU * ((k * m) % N_FFT) as f64 / N_FFT as f64;
                cs[k][m] = (a.cos() * wk / N_FFT as f64) as f32;
                sn[k][m] = (a.sin() * wk / N_FFT as f64) as f32;
            }
        }
        for f in 0..frames {
            let mut frame = [0f32; N_FFT];
            for k in 0..bins {
                let mag = spec[k * frames + f].exp();
                let ph = spec[(bins + k) * frames + f].sin();
                let (re, im) = (mag * ph.cos(), mag * ph.sin());
                let im = if k == 0 || k == bins - 1 { 0.0 } else { im };
                for m in 0..N_FFT {
                    frame[m] += re * cs[k][m] - im * sn[k][m];
                }
            }
            for m in 0..N_FFT {
                ola[f * HOP + m] += frame[m] * win[m];
                env[f * HOP + m] += win[m] * win[m];
            }
        }
        let pad = N_FFT / 2;
        let len = (frames - 1) * HOP;
        (0..len)
            .map(|i| {
                let e = env[pad + i];
                if e > 1e-11 {
                    ola[pad + i] / e
                } else {
                    ola[pad + i]
                }
            })
            .collect()
    }

    pub fn synthesize(
        &self,
        tokens: &[usize],
        style: &[f32],
        speed: f32,
        rng: Option<&mut Rng>,
        trace: Trace,
    ) -> Output {
        let t = tokens.len();
        let (sa, sp) = (&style[..STY], &style[STY..2 * STY]);
        let t_en = self.text_encoder(tokens);
        trace("t_en", &t_en);
        let bd = self.albert(tokens, trace);
        trace("bert", &bd);
        let d_en_t = self.lin("bert_encoder", &bd, t, ALB_HID, HID); // [T][HID]
        trace("d_en", &transpose(&d_en_t, t, HID));
        let d = self.duration_encoder(&d_en_t, t, sp);
        trace("dur_enc", &d);
        let x = self.lstm("predictor.lstm", &d, t, HID + STY);
        trace("dur_lstm", &x);
        let logits = self.lin("predictor.duration_proj.linear_layer", &x, t, HID, MAX_DUR);
        let dur: Vec<f32> = logits
            .chunks_exact(MAX_DUR)
            .map(|r| r.iter().map(|&v| sigmoid(v)).sum::<f32>() / speed)
            .collect();
        trace("dur", &dur);
        let pr: Vec<u32> = dur
            .iter()
            .map(|&v| v.round_ties_even().max(1.0) as u32)
            .collect();
        let nf: usize = pr.iter().map(|&v| v as usize).sum();
        let mut frame_tok = Vec::with_capacity(nf);
        for (ti, &n) in pr.iter().enumerate() {
            frame_tok.extend(std::iter::repeat_n(ti, n as usize));
        }
        // prosody: en^T `[F][320]`
        let dc = HID + STY;
        let mut en_t = vec![0f32; nf * dc];
        for (f, &ti) in frame_tok.iter().enumerate() {
            en_t[f * dc..(f + 1) * dc].copy_from_slice(&d[ti * dc..(ti + 1) * dc]);
        }
        let sh = self.lstm("predictor.shared", &en_t, nf, dc);
        trace("shared", &sh);
        let sh = transpose(&sh, nf, HID);
        let mut curves = Vec::new();
        for name in ["F0", "N"] {
            let (y, l) =
                self.adain_resblk(&format!("predictor.{name}.0"), &sh, HID, HID, nf, false, sp);
            let (y, l) = self.adain_resblk(
                &format!("predictor.{name}.1"),
                &y,
                HID,
                HID / 2,
                l,
                true,
                sp,
            );
            let (y, l) = self.adain_resblk(
                &format!("predictor.{name}.2"),
                &y,
                HID / 2,
                HID / 2,
                l,
                false,
                sp,
            );
            let (y, _) = self.conv(
                &format!("predictor.{name}_proj"),
                &y,
                HID / 2,
                l,
                1,
                1,
                1,
                0,
                1,
            );
            trace(name, &y);
            curves.push(y);
        }
        let (f0, nn) = (&curves[0], &curves[1]);
        // decoder
        let mut asr = vec![0f32; HID * nf];
        for c in 0..HID {
            for (f, &ti) in frame_tok.iter().enumerate() {
                asr[c * nf + f] = t_en[c * t + ti];
            }
        }
        trace("asr", &asr);
        let (f0c, _) = self.conv("decoder.F0_conv", f0, 1, 2 * nf, 1, 3, 2, 1, 1);
        let (nc, _) = self.conv("decoder.N_conv", nn, 1, 2 * nf, 1, 3, 2, 1, 1);
        let mut x = [asr.as_slice(), &f0c, &nc].concat();
        let ch = 128;
        let (y, _) = self.adain_resblk("decoder.encode", &x, HID + 2, ch, nf, false, sa);
        trace("dec_encode", &y);
        x = y;
        let (asr_res, _) = self.conv("decoder.asr_res.0", &asr, HID, nf, 64, 1, 1, 0, 1);
        let mut l = nf;
        for i in 0..4 {
            let inp = [x.as_slice(), &asr_res, &f0c, &nc].concat();
            let (y, l2) = self.adain_resblk(
                &format!("decoder.decode.{i}"),
                &inp,
                ch + 66,
                ch,
                l,
                i == 3,
                sa,
            );
            trace(&format!("dec_decode{i}"), &y);
            x = y;
            l = l2;
        }
        let (src, har, hframes) = self.harmonic_source(f0, rng);
        trace("har_source", &src);
        trace("har", &har);
        let wav = self.generator(x, l, &har, hframes, sa, trace);
        Output { wav, durations: pr }
    }

    /// iSTFTNet generator: decoder features `[128][l]` + source spectrum `[22][hframes]` -> waveform.
    pub fn generator(
        &self,
        mut x: Vec<f32>,
        mut l: usize,
        har: &[f32],
        hframes: usize,
        sa: &[f32],
        trace: Trace,
    ) -> Vec<f32> {
        let g = "decoder.generator";
        let mut c = 128;
        let rates = [(10usize, 20usize), (6, 12)];
        for (i, &(u, k)) in rates.iter().enumerate() {
            leaky_relu(&mut x, 0.1);
            let co = c / 2;
            let (mut xs, ls) = if i == 0 {
                self.conv(
                    &format!("{g}.noise_convs.0"),
                    har,
                    22,
                    hframes,
                    co,
                    12,
                    6,
                    3,
                    1,
                )
            } else {
                self.conv(
                    &format!("{g}.noise_convs.1"),
                    har,
                    22,
                    hframes,
                    co,
                    1,
                    1,
                    0,
                    1,
                )
            };
            trace(&format!("gen_noise_conv{i}"), &xs);
            self.adain_resblock1(
                &format!("{g}.noise_res.{i}"),
                &mut xs,
                co,
                ls,
                if i == 0 { 7 } else { 11 },
                sa,
            );
            trace(&format!("gen_noise_res{i}"), &xs);
            let (mut y, mut ly) = conv_transpose1d(
                &x,
                c,
                l,
                self.p(&format!("{g}.ups.{i}.weight")),
                Some(self.p(&format!("{g}.ups.{i}.bias"))),
                co,
                k,
                u,
                (k - u) / 2,
                0,
                1,
            );
            if i == rates.len() - 1 {
                let mut p = vec![0f32; co * (ly + 1)];
                for cc in 0..co {
                    p[cc * (ly + 1)] = y[cc * ly + 1];
                    p[cc * (ly + 1) + 1..(cc + 1) * (ly + 1)]
                        .copy_from_slice(&y[cc * ly..(cc + 1) * ly]);
                }
                y = p;
                ly += 1;
            }
            trace(&format!("gen_up{i}"), &y);
            assert_eq!(ly, ls, "generator stage {i}: {ly} vs {ls}");
            for (yv, sv) in y.iter_mut().zip(&xs) {
                *yv += sv;
            }
            let mut a = y.clone();
            self.adain_resblock1(&format!("{g}.resblocks.{}", 2 * i), &mut a, co, ly, 3, sa);
            let mut b = y;
            self.adain_resblock1(
                &format!("{g}.resblocks.{}", 2 * i + 1),
                &mut b,
                co,
                ly,
                3,
                sa,
            );
            for (av, bv) in a.iter_mut().zip(&b) {
                *av = (*av + bv) / 2.0;
            }
            trace(&format!("gen_stage{i}"), &a);
            x = a;
            l = ly;
            c = co;
        }
        leaky_relu(&mut x, 0.01);
        let (post, _) = self.conv(&format!("{g}.conv_post"), &x, c, l, N_FFT + 2, 7, 1, 3, 1);
        trace("gen_post", &post);
        let wav = Self::istft(&post, l);
        trace("wav", &wav);
        wav
    }
}
