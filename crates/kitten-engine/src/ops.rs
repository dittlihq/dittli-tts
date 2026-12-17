//! Kernels. Feature maps are channel-major `[C][L]`; sequences fed to LSTMs and attention are
//! time-major `[T][C]`. Weights keep torch's layouts.

use crate::simd::{cos_cycles, F4};

#[inline]
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let (a, b) = (&a[..n], &b[..n]);
    let mut s0 = F4::splat(0.0);
    let mut s1 = F4::splat(0.0);
    let mut i = 0;
    while i + 8 <= n {
        s0 = s0.mul_add(F4::load(&a[i..]), F4::load(&b[i..]));
        s1 = s1.mul_add(F4::load(&a[i + 4..]), F4::load(&b[i + 4..]));
        i += 8;
    }
    if i + 4 <= n {
        s0 = s0.mul_add(F4::load(&a[i..]), F4::load(&b[i..]));
        i += 4;
    }
    let mut s = s0.add(s1).hsum();
    while i < n {
        s += a[i] * b[i];
        i += 1;
    }
    s
}

#[inline]
fn axpy(y: &mut [f32], a: f32, x: &[f32]) {
    for (yi, xi) in y.iter_mut().zip(x) {
        *yi += a * xi;
    }
}

/// `linear` in 4 rows x 4 outputs dot-product register tiles.
fn linear_tiles(
    x: &[f32],
    t: usize,
    w: &[f32],
    b: Option<&[f32]>,
    n_in: usize,
    n_out: usize,
) -> Vec<f32> {
    let mut y = vec![0f32; t * n_out];
    let bias = |o: usize| b.map_or(0.0, |b| b[o]);
    let t4 = t / 4 * 4;
    let o4 = n_out / 4 * 4;
    for ti in (0..t4).step_by(4) {
        for o in (0..o4).step_by(4) {
            let mut acc = [F4::splat(0.0); 16];
            assert!((ti + 4) * n_in <= x.len() && (o + 4) * n_in <= w.len());
            // SAFETY: rows ti..ti+4 of x and o..o+4 of w are in bounds (asserted above).
            unsafe {
                let xp: [*const f32; 4] = std::array::from_fn(|r| x.as_ptr().add((ti + r) * n_in));
                let wp: [*const f32; 4] = std::array::from_fn(|r| w.as_ptr().add((o + r) * n_in));
                for i in (0..n_in).step_by(4) {
                    let xv: [F4; 4] = std::array::from_fn(|r| F4::loadp(xp[r].add(i)));
                    for c in 0..4 {
                        let wv = F4::loadp(wp[c].add(i));
                        for r in 0..4 {
                            acc[r * 4 + c] = acc[r * 4 + c].mul_add(xv[r], wv);
                        }
                    }
                }
            }
            for r in 0..4 {
                for c in 0..4 {
                    y[(ti + r) * n_out + o + c] = acc[r * 4 + c].hsum() + bias(o + c);
                }
            }
        }
        for o in o4..n_out {
            for r in 0..4 {
                y[(ti + r) * n_out + o] = dot(
                    &x[(ti + r) * n_in..(ti + r + 1) * n_in],
                    &w[o * n_in..(o + 1) * n_in],
                ) + bias(o);
            }
        }
    }
    for ti in t4..t {
        for o in 0..n_out {
            y[ti * n_out + o] =
                dot(&x[ti * n_in..(ti + 1) * n_in], &w[o * n_in..(o + 1) * n_in]) + bias(o);
        }
    }
    y
}

/// x `[T][IN]`, w `[OUT][IN]` -> `[T][OUT]`.
pub fn linear(
    x: &[f32],
    t: usize,
    w: &[f32],
    b: Option<&[f32]>,
    n_in: usize,
    n_out: usize,
) -> Vec<f32> {
    if t >= 4 && n_in.is_multiple_of(4) {
        return linear_tiles(x, t, w, b, n_in, n_out);
    }
    let mut y = vec![0f32; t * n_out];
    for ti in 0..t {
        let xr = &x[ti * n_in..(ti + 1) * n_in];
        for o in 0..n_out {
            y[ti * n_out + o] = dot(xr, &w[o * n_in..(o + 1) * n_in]) + b.map_or(0.0, |b| b[o]);
        }
    }
    y
}

// output tile of the convolution kernel: TR channels x 4*TV samples (best of 2-8 x 8-24 in V8)
const TR: usize = 2;
const TV: usize = 4;

/// One `R` channels x `4V` samples output tile. `wt` holds the weights packed per channel tile as
/// `[CIN][K][R]`.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn conv_tile<const R: usize, const V: usize>(
    x: &[f32],
    cin: usize,
    lx: usize,
    wt: &[f32],
    k: usize,
    dil: usize,
    j: usize,
    y: &mut [f32],
    co: usize,
    lout: usize,
    bias: &[f32],
) {
    assert!(cin >= 1 && (cin - 1) * lx + j + (k - 1) * dil + 4 * V <= x.len());
    assert!(wt.len() >= cin * k * R && bias.len() >= R);
    assert!((co + R - 1) * lout + j + 4 * V <= y.len());
    let mut acc = [[F4::splat(0.0); V]; R];
    // SAFETY: every read below is within the bounds asserted above.
    unsafe {
        let mut wp = wt.as_ptr();
        for ci in 0..cin {
            let xr = x.as_ptr().add(ci * lx + j);
            for kk in 0..k {
                let xo = xr.add(kk * dil);
                let xv: [F4; V] = std::array::from_fn(|v| F4::loadp(xo.add(4 * v)));
                for r in 0..R {
                    let wv = F4::splatp(wp.add(r));
                    for v in 0..V {
                        acc[r][v] = acc[r][v].mul_add(wv, xv[v]);
                    }
                }
                wp = wp.add(R);
            }
        }
        for r in 0..R {
            let bv = F4::splat(bias[r]);
            let yp = y.as_mut_ptr().add((co + r) * lout + j);
            for v in 0..V {
                acc[r][v].add(bv).storep(yp.add(4 * v));
            }
        }
    }
}

/// Stride-1 convolution without padding: `y[co][j] = sum w[co][ci][k] * x[ci][j + k*dil]`,
/// x `[CIN][LX]`, in 4-channel x 8-sample register tiles.
#[allow(clippy::too_many_arguments)]
fn conv_valid(
    x: &[f32],
    cin: usize,
    lx: usize,
    w: &[f32],
    b: Option<&[f32]>,
    cout: usize,
    k: usize,
    dil: usize,
    lout: usize,
) -> Vec<f32> {
    let tile = 4 * TV;
    if !lout.is_multiple_of(tile) {
        // pad to whole tiles rather than run a scalar tail
        let lp = lout.div_ceil(tile) * tile;
        let xp = pad_rows(x, cin, lx, 0, lp - lout);
        let yp = conv_valid(&xp, cin, lx + lp - lout, w, b, cout, k, dil, lp);
        let mut y = vec![0f32; cout * lout];
        for co in 0..cout {
            y[co * lout..(co + 1) * lout].copy_from_slice(&yp[co * lp..co * lp + lout]);
        }
        return y;
    }
    let mut y = vec![0f32; cout * lout];
    let bias = |o: usize| b.map_or(0.0, |b| b[o]);
    let co4 = cout / TR * TR;
    let j8 = lout / (4 * TV) * (4 * TV);
    let mut wt = vec![0f32; cin * k * TR];
    let mut bt = [0f32; TR];
    for co in (0..co4).step_by(TR) {
        for ci in 0..cin {
            for kk in 0..k {
                for r in 0..TR {
                    wt[(ci * k + kk) * TR + r] = w[((co + r) * cin + ci) * k + kk];
                }
            }
        }
        for (r, v) in bt.iter_mut().enumerate() {
            *v = bias(co + r);
        }
        for j in (0..j8).step_by(4 * TV) {
            conv_tile::<TR, TV>(x, cin, lx, &wt, k, dil, j, &mut y, co, lout, &bt);
        }
    }
    // channel tail: one output channel at a time, vectorised along time
    for co in co4..cout {
        let row = &mut y[co * lout..(co + 1) * lout];
        row.fill(bias(co));
        for ci in 0..cin {
            for kk in 0..k {
                let wv = w[(co * cin + ci) * k + kk];
                let off = ci * lx + kk * dil;
                axpy(row, wv, &x[off..off + lout]);
            }
        }
    }
    y
}

fn pad_rows(x: &[f32], c: usize, l: usize, left: usize, right: usize) -> Vec<f32> {
    let lp = l + left + right;
    let mut p = vec![0f32; c * lp];
    for ci in 0..c {
        p[ci * lp + left..ci * lp + left + l].copy_from_slice(&x[ci * l..(ci + 1) * l]);
    }
    p
}

/// Conv1d on `[CIN][L]`, weight `[COUT][CIN][K]`, zero padding. Strided convolutions run as
/// stride-1 convolutions over the input's polyphase components.
#[allow(clippy::too_many_arguments)]
pub fn conv1d(
    x: &[f32],
    cin: usize,
    l: usize,
    w: &[f32],
    b: Option<&[f32]>,
    cout: usize,
    k: usize,
    stride: usize,
    pad: usize,
    dil: usize,
) -> (Vec<f32>, usize) {
    let lout = (l + 2 * pad - dil * (k - 1) - 1) / stride + 1;
    if stride == 1 {
        let xp = pad_rows(x, cin, l, pad, pad);
        return (
            conv_valid(&xp, cin, l + 2 * pad, w, b, cout, k, dil, lout),
            lout,
        );
    }
    assert_eq!(dil, 1);
    let s = stride;
    let m = k.div_ceil(s);
    let lx = lout + m - 1;
    // phase (ci, r): xr[i] = x[ci][i*s + r - pad]
    let mut xp = vec![0f32; cin * s * lx];
    for ci in 0..cin {
        for r in 0..s {
            let row = &mut xp[(ci * s + r) * lx..(ci * s + r + 1) * lx];
            for (i, v) in row.iter_mut().enumerate() {
                let src = (i * s + r) as isize - pad as isize;
                if src >= 0 && (src as usize) < l {
                    *v = x[ci * l + src as usize];
                }
            }
        }
    }
    let mut wp = vec![0f32; cout * cin * s * m];
    for co in 0..cout {
        for ci in 0..cin {
            for kk in 0..k {
                let (r, mm) = (kk % s, kk / s);
                wp[((co * cin + ci) * s + r) * m + mm] = w[(co * cin + ci) * k + kk];
            }
        }
    }
    (conv_valid(&xp, cin * s, lx, &wp, b, cout, m, 1, lout), lout)
}
pub fn transpose(x: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut y = vec![0f32; rows * cols];
    for r in 0..rows {
        for c in 0..cols {
            y[c * rows + r] = x[r * cols + c];
        }
    }
    y
}

/// ConvTranspose1d on `[CIN][L]`, weight `[CIN][COUT/groups][K]`. Ungrouped ones run as one
/// stride-1 convolution per output phase.
#[allow(clippy::too_many_arguments)]
pub fn conv_transpose1d(
    x: &[f32],
    cin: usize,
    l: usize,
    w: &[f32],
    b: Option<&[f32]>,
    cout: usize,
    k: usize,
    stride: usize,
    pad: usize,
    out_pad: usize,
    groups: usize,
) -> (Vec<f32>, usize) {
    let lout = (l - 1) * stride + k + out_pad - 2 * pad;
    if groups == 1 {
        let s = stride;
        let mut y = vec![0f32; cout * lout];
        for r in 0..s.min(k) {
            let m = (k - r).div_ceil(s);
            // z[q] = sum_m W[ci][co][r + m*s] x[ci][q - m]; output n = q*s + r - pad
            let mut wr = vec![0f32; cout * cin * m];
            for co in 0..cout {
                for ci in 0..cin {
                    for t in 0..m {
                        wr[(co * cin + ci) * m + t] = w[(ci * cout + co) * k + r + (m - 1 - t) * s];
                    }
                }
            }
            let xp = pad_rows(x, cin, l, m - 1, m - 1);
            let lz = l + m - 1;
            let z = conv_valid(&xp, cin, l + 2 * (m - 1), &wr, b, cout, m, 1, lz);
            for co in 0..cout {
                for q in 0..lz {
                    let n = (q * s + r) as isize - pad as isize;
                    if n >= 0 && (n as usize) < lout {
                        y[co * lout + n as usize] = z[co * lz + q];
                    }
                }
            }
        }
        // output positions no tap reaches (only with output padding) hold the bias
        if out_pad > 0 {
            for co in 0..cout {
                for n in 0..lout {
                    let reach = (0..k).any(|kk| {
                        let p = n + pad;
                        p >= kk && (p - kk).is_multiple_of(s) && (p - kk) / s < l
                    });
                    if !reach {
                        y[co * lout + n] = b.map_or(0.0, |b| b[co]);
                    }
                }
            }
        }
        return (y, lout);
    }
    let full = (l - 1) * stride + k + out_pad;
    let cin_g = cin / groups;
    let cout_g = cout / groups;
    let mut y = vec![0f32; cout * lout];
    let mut acc = vec![0f32; full];
    for co in 0..cout {
        let g = co / cout_g;
        let col = co % cout_g;
        acc.fill(0.0);
        for ci in g * cin_g..(g + 1) * cin_g {
            let xr = &x[ci * l..(ci + 1) * l];
            let wr = &w[(ci * cout_g + col) * k..(ci * cout_g + col + 1) * k];
            for (i, &xv) in xr.iter().enumerate() {
                axpy(&mut acc[i * stride..i * stride + k], xv, wr);
            }
        }
        let yr = &mut y[co * lout..(co + 1) * lout];
        yr.copy_from_slice(&acc[pad..pad + lout]);
        if let Some(b) = b {
            for v in yr.iter_mut() {
                *v += b[co];
            }
        }
    }
    (y, lout)
}

/// Snake: `v + sin(a v)^2 / a` per channel of `[C][L]`.
pub fn snake(x: &mut [f32], c: usize, l: usize, alpha: &[f32]) {
    for ci in 0..c {
        let a = alpha[ci];
        let h = 0.5 / a;
        let (vs, vh) = (F4::splat(a / std::f32::consts::PI), F4::splat(h));
        let row = &mut x[ci * l..(ci + 1) * l];
        let mut j = 0;
        while j + 4 <= l {
            let v = F4::load(&row[j..]);
            // sin^2(av) = (1 - cos(2av)) / 2
            let c2 = cos_cycles(v.mul(vs));
            v.add(vh).sub(vh.mul(c2)).store(&mut row[j..j + 4]);
            j += 4;
        }
        for v in &mut row[j..] {
            let sn = (a * *v).sin();
            *v += sn * sn / a;
        }
    }
}

pub fn leaky_relu(x: &mut [f32], slope: f32) {
    for v in x.iter_mut() {
        if *v < 0.0 {
            *v *= slope;
        }
    }
}

/// LayerNorm over the last axis of `[T][C]`.
pub fn layer_norm_rows(x: &mut [f32], c: usize, g: Option<&[f32]>, b: Option<&[f32]>, eps: f32) {
    for row in x.chunks_exact_mut(c) {
        let mean = row.iter().sum::<f32>() / c as f32;
        let var = row.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / c as f32;
        let inv = 1.0 / (var + eps).sqrt();
        for (i, v) in row.iter_mut().enumerate() {
            let n = (*v - mean) * inv;
            *v = n * g.map_or(1.0, |g| g[i]) + b.map_or(0.0, |b| b[i]);
        }
    }
}

/// LayerNorm over channels of a channel-major `[C][L]` map.
pub fn layer_norm_channels(x: &mut [f32], c: usize, l: usize, g: &[f32], b: &[f32], eps: f32) {
    for j in 0..l {
        let mut mean = 0f32;
        for ci in 0..c {
            mean += x[ci * l + j];
        }
        mean /= c as f32;
        let mut var = 0f32;
        for ci in 0..c {
            let d = x[ci * l + j] - mean;
            var += d * d;
        }
        let inv = 1.0 / (var / c as f32 + eps).sqrt();
        for ci in 0..c {
            let v = &mut x[ci * l + j];
            *v = (*v - mean) * inv * g[ci] + b[ci];
        }
    }
}

/// AdaIN: `(1 + gamma) * instance_norm(x) + beta`; `gb` holds gamma `[C]` then beta `[C]`.
pub fn adain(x: &mut [f32], c: usize, l: usize, gb: &[f32], affine: Option<(&[f32], &[f32])>) {
    for ci in 0..c {
        let row = &mut x[ci * l..(ci + 1) * l];
        let mean = row.iter().sum::<f32>() / l as f32;
        let var = row.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / l as f32;
        let inv = 1.0 / (var + 1e-5).sqrt();
        let (aw, ab) = affine.map_or((1.0, 0.0), |(w, b)| (w[ci], b[ci]));
        let scale = (1.0 + gb[ci]) * inv * aw;
        let shift = (1.0 + gb[ci]) * ab + gb[c + ci] - mean * scale;
        for v in row.iter_mut() {
            *v = *v * scale + shift;
        }
    }
}

pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

pub fn gelu_new(x: f32) -> f32 {
    0.5 * x * (1.0 + (0.797_884_6 * (x + 0.044715 * x * x * x)).tanh())
}

/// Bidirectional single-layer LSTM (torch gate order i, f, g, o). x `[T][IN]` -> `[T][2H]`.
pub struct LstmDir<'a> {
    pub w_ih: &'a [f32],
    pub w_hh: &'a [f32],
    pub b_ih: &'a [f32],
    pub b_hh: &'a [f32],
}

pub fn bilstm(x: &[f32], t: usize, n_in: usize, h: usize, fw: LstmDir, bw: LstmDir) -> Vec<f32> {
    let mut y = vec![0f32; t * 2 * h];
    for (dir, p) in [fw, bw].into_iter().enumerate() {
        let mut bias = p.b_ih.to_vec();
        for (a, b) in bias.iter_mut().zip(p.b_hh) {
            *a += b;
        }
        let pre = linear(x, t, p.w_ih, Some(&bias), n_in, 4 * h);
        let mut hs = vec![0f32; h];
        let mut cs = vec![0f32; h];
        let mut g = vec![0f32; 4 * h];
        for step in 0..t {
            let ti = if dir == 0 { step } else { t - 1 - step };
            for r in 0..4 * h {
                g[r] = pre[ti * 4 * h + r] + dot(&p.w_hh[r * h..(r + 1) * h], &hs);
            }
            for j in 0..h {
                let i = sigmoid(g[j]);
                let f = sigmoid(g[h + j]);
                let gg = g[2 * h + j].tanh();
                let o = sigmoid(g[3 * h + j]);
                cs[j] = f * cs[j] + i * gg;
                hs[j] = o * cs[j].tanh();
            }
            y[ti * 2 * h + dir * h..ti * 2 * h + dir * h + h].copy_from_slice(&hs);
        }
    }
    y
}
