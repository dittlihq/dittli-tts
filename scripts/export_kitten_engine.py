"""Write the weight file of the Rust Pico engine from a Kitten TTS 2 Pico safetensors checkpoint.

Folds weight norm (w = g * v / |v|, norm over every dim but 0), drops modules synthesis never reads
(ALBERT pooler) and keeps torch's tensor names. The output is a safetensors file, which the engine
parses without a crate.

With --quant, matrices and conv kernels of at least MIN_QUANT values are stored as symmetric
blockwise int4 or int8 over the flattened tensor, with one f16 scale per block: `<name>.q` (int4
packed two per byte, low nibble first, offset by 8; or int8) and `<name>.s`. The metadata entry
`<name>` = `q4:<block>:<d0>x<d1>...` gives the format and shape. The engine dequantizes at load.

    uv run python scripts/export_kitten_engine.py kitten_tts_2_pico_en.safetensors en.weights --quant int4
"""

import argparse
import json
import struct

import numpy as np

DROP = ("bert.pooler.",)


def read_safetensors(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
        data = f.read()
    out = {}
    for name, info in header.items():
        if name == "__metadata__":
            continue
        assert info["dtype"] == "F32", (name, info["dtype"])
        a, b = info["data_offsets"]
        out[name] = np.frombuffer(data[a:b], np.float32).reshape(info["shape"])
    return out


def write_safetensors(path, tensors, metadata=None):
    header, blobs, off = {}, [], 0
    for name, arr in tensors.items():
        arr = np.ascontiguousarray(arr)
        dtype = {np.float32: "F32", np.float16: "F16", np.int8: "I8", np.uint8: "U8"}[arr.dtype.type]
        raw = arr.tobytes()
        header[name] = {"dtype": dtype, "shape": list(arr.shape), "data_offsets": [off, off + len(raw)]}
        blobs.append(raw)
        off += len(raw)
    if metadata:
        header["__metadata__"] = metadata
    h = json.dumps(header, separators=(",", ":")).encode()
    h += b" " * (-len(h) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(h)))
        f.write(h)
        for b in blobs:
            f.write(b)


def fold(weights):
    out = {}
    for name, w in weights.items():
        if name.startswith(DROP) or name.endswith(".weight_g"):
            continue
        if name.endswith(".weight_v"):
            base = name[: -len("_v")]
            g = weights[base + "_g"]
            norm = np.sqrt((w.astype(np.float64) ** 2).sum(axis=tuple(range(1, w.ndim)), keepdims=True))
            out[base] = (g * w / norm).astype(np.float32)
        else:
            out[name] = w
    return out


MIN_QUANT = 4096


def quantize(w, bits, block):
    """Blockwise symmetric quantization; per block, the scale with the least squared error
    among a few fractions of max|w|."""
    qmax = 7 if bits == 4 else 127
    flat = w.astype(np.float32).reshape(-1)
    n = flat.size
    pad = -n % block
    x = np.concatenate([flat, np.zeros(pad, np.float32)]).reshape(-1, block)
    amax = np.abs(x).max(axis=1, keepdims=True)
    amax[amax == 0] = 1e-8
    best_err = np.full((x.shape[0], 1), np.inf, np.float32)
    best_s = amax / qmax
    for frac in np.linspace(0.6, 1.0, 17):
        s = (amax * frac / qmax).astype(np.float16).astype(np.float32)
        s[s == 0] = np.float32(6e-8)
        q = np.clip(np.round(x / s), -qmax - 1, qmax)
        err = ((q * s - x) ** 2).sum(axis=1, keepdims=True)
        better = err < best_err
        best_err = np.where(better, err, best_err)
        best_s = np.where(better, s, best_s)
    q = np.clip(np.round(x / best_s), -qmax - 1, qmax).astype(np.int8).reshape(-1)
    scales = best_s.reshape(-1).astype(np.float16)
    if bits == 8:
        return q[: n + pad], scales
    u = (q + 8).astype(np.uint8)
    if u.size % 2:
        u = np.concatenate([u, np.zeros(1, np.uint8)])
    return (u[0::2] | (u[1::2] << 4)).astype(np.uint8), scales


def dequantize(q, scales, bits, block, shape):
    if bits == 4:
        v = np.empty(q.size * 2, np.int8)
        v[0::2] = (q & 15).astype(np.int8) - 8
        v[1::2] = (q >> 4).astype(np.int8) - 8
    else:
        v = q
    n = int(np.prod(shape))
    v = v[: scales.size * block].astype(np.float32).reshape(-1, block) * scales.astype(np.float32)[:, None]
    return v.reshape(-1)[:n].reshape(shape)


def export(weights, quant=None, block=32):
    tensors, meta = {}, {"format": "kitten2-pico", "version": "1"}
    for name, w in weights.items():
        if quant and w.ndim >= 2 and w.size >= MIN_QUANT:
            bits = 4 if quant == "int4" else 8
            q, s = quantize(w, bits, block)
            tensors[name + ".q"], tensors[name + ".s"] = q, s
            meta[name] = f"q{bits}:{block}:" + "x".join(map(str, w.shape))
        else:
            tensors[name] = w
    return tensors, meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--quant", choices=["int4", "int8"])
    ap.add_argument("--block", type=int, default=32)
    a = ap.parse_args()
    tensors, meta = export(fold(read_safetensors(a.src)), a.quant, a.block)
    write_safetensors(a.dst, tensors, meta)


if __name__ == "__main__":
    main()
