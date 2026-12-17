//! Kernels. Feature maps are channel-major `[C][L]`; sequences fed to LSTMs and attention are
//! time-major `[T][C]`. Weights keep torch's layouts.

#[inline]
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let (a, b) = (&a[..n], &b[..n]);
    let mut acc = [0f32; 8];
    let chunks = n / 8;
    for c in 0..chunks {
        let o = c * 8;
        for j in 0..8 {
            acc[j] += a[o + j] * b[o + j];
        }
    }
    let mut s = (acc[0] + acc[4]) + (acc[1] + acc[5]) + ((acc[2] + acc[6]) + (acc[3] + acc[7]));
    for i in chunks * 8..n {
        s += a[i] * b[i];
    }
    s
}

#[inline]
fn axpy(y: &mut [f32], a: f32, x: &[f32]) {
    for (yi, xi) in y.iter_mut().zip(x) {
        *yi += a * xi;
    }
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
    let mut y = vec![0f32; t * n_out];
    for ti in 0..t {
        let xr = &x[ti * n_in..(ti + 1) * n_in];
        let yr = &mut y[ti * n_out..(ti + 1) * n_out];
        for o in 0..n_out {
            yr[o] = dot(xr, &w[o * n_in..(o + 1) * n_in]) + b.map_or(0.0, |b| b[o]);
        }
    }
    y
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

/// Conv1d on `[CIN][L]`, weight `[COUT][CIN][K]`, zero padding.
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
    let mut y = vec![0f32; cout * lout];
    for co in 0..cout {
        let yr = &mut y[co * lout..(co + 1) * lout];
        if let Some(b) = b {
            yr.fill(b[co]);
        }
        for ci in 0..cin {
            let xr = &x[ci * l..(ci + 1) * l];
            let wr = &w[(co * cin + ci) * k..(co * cin + ci + 1) * k];
            for (kk, &wv) in wr.iter().enumerate() {
                // output j reads input j*stride + kk*dil - pad
                let off = (kk * dil) as isize - pad as isize;
                if stride == 1 {
                    let j0 = (-off).max(0) as usize;
                    let j1 = ((l as isize - off).min(lout as isize)).max(0) as usize;
                    if j0 < j1 {
                        let s = (j0 as isize + off) as usize;
                        axpy(&mut yr[j0..j1], wv, &xr[s..s + (j1 - j0)]);
                    }
                } else {
                    for (j, yv) in yr.iter_mut().enumerate() {
                        let i = (j * stride) as isize + off;
                        if i >= 0 && (i as usize) < l {
                            *yv += wv * xr[i as usize];
                        }
                    }
                }
            }
        }
    }
    (y, lout)
}

/// ConvTranspose1d on `[CIN][L]`, weight `[CIN][COUT/groups][K]`.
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
