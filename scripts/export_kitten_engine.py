"""Write the weight file of the Rust Pico engine from a Kitten TTS 2 Pico safetensors checkpoint.

Folds weight norm (w = g * v / |v|, norm over every dim but 0), drops modules synthesis never reads
(ALBERT pooler) and keeps torch's tensor names. The output is a safetensors file, which the engine
parses without a crate.

    uv run python scripts/export_kitten_engine.py kitten_tts_2_pico_en.safetensors out/en.weights
"""

import json
import struct
import sys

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


def main(src, dst):
    write_safetensors(dst, fold(read_safetensors(src)), {"format": "kitten2-pico", "version": "1"})


if __name__ == "__main__":
    main(*sys.argv[1:3])
