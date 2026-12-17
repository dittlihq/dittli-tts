"""Build the assets of a Kitten TTS 2 Pico language pack.

Downloads the Apache-2.0 files of KittenML/kitten-tts-2-pico (development
time only; the npm packages vendor the output and never fetch from
HuggingFace) and writes them in the layout @dittli/tts-core expects:

    <out>/<prefix>/metadata.json     architecture "kitten2", vocab, voices
    <out>/<prefix>/model.weights     Pico engine weights, int4 (see export_kitten_engine.py)
    <out>/<prefix>/voices/<key>.bin  float16 style table [510, 256]

English additionally gets the G2P data:

    <out>/<prefix>/lexicon.json      misaki us_gold / us_silver + CMUdict
    <out>/<prefix>/g2p_bart.bin      BART fallback weights, float16
    <out>/<prefix>/g2p_bart.json     tensor index + BART config

misaki's lexicons come from the installed `misaki` package (Apache-2.0);
pass its data directory with --misaki-data. espeak-ng data is never used.

Usage:
    python scripts/build_kitten_pack.py en packages/tts-en/assets \
        --misaki-data <site-packages>/misaki/data
"""

from __future__ import annotations

import argparse
import io
import json
import os
import struct
import urllib.request
import zipfile

import export_kitten_engine as engine_export
import numpy as np

REPO = "https://huggingface.co/KittenML/kitten-tts-2-pico/resolve/main/"
CACHE = os.path.join(os.path.expanduser("~"), ".cache", "dittli-kitten")

# kittenml 0.9.9 kittentts2_tiny/model.py
END_TOKEN = 10
GAP_SECONDS = 0.15
SAMPLE_RATE = 24000


def fetch(name: str) -> bytes:
    path = os.path.join(CACHE, name)
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with urllib.request.urlopen(REPO + name) as r:
            data = r.read()
        with open(path + ".part", "wb") as f:
            f.write(data)
        os.replace(path + ".part", path)
    with open(path, "rb") as f:
        return f.read()


def read_npz(data: bytes) -> dict[str, np.ndarray]:
    out = {}
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        for name in z.namelist():
            out[name.removesuffix(".npy")] = np.load(io.BytesIO(z.read(name)))
    return out


def read_safetensors(data: bytes) -> dict[str, np.ndarray]:
    dtypes = {"F32": np.float32, "F16": np.float16, "I64": np.int64}
    (n,) = struct.unpack("<Q", data[:8])
    header = json.loads(data[8 : 8 + n])
    body = data[8 + n :]
    out = {}
    for name, info in header.items():
        if name == "__metadata__":
            continue
        a, b = info["data_offsets"]
        out[name] = np.frombuffer(body[a:b], dtype=dtypes[info["dtype"]]).reshape(info["shape"])
    return out


def write(path: str, data: bytes) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(data)
    print(f"  {path}  {len(data) / 1e6:.2f} MB")


def build_voices(lang: str, config: dict, prefix: str, out: str) -> list[dict]:
    packs = read_npz(fetch(f"voices_{lang}.npz"))
    entries = []
    for v in config["voices"][lang]:
        table = packs[v["key"]]
        assert table.shape == (510, 256), table.shape
        rel = f"{prefix}/voices/{v['key']}.bin"
        write(os.path.join(out, rel), table.astype("<f2").tobytes())
        entries.append(
            {
                "key": v["key"],
                "name": v["name"],
                "description": v.get("description", ""),
                "file": rel,
                "dtype": "float16",
            }
        )
    return entries


def build_english_g2p(prefix: str, out: str, misaki_data: str) -> None:
    lex = {}
    for name in ("us_gold", "us_silver"):
        with open(os.path.join(misaki_data, f"{name}.json"), encoding="utf-8") as f:
            lex[name.removeprefix("us_")] = json.load(f)
    lex["cmu"] = json.loads(fetch("g2p/cmu_misaki_us.json"))
    data = json.dumps(lex, ensure_ascii=False, separators=(",", ":"), sort_keys=True)
    write(os.path.join(out, prefix, "lexicon.json"), data.encode())

    config = json.loads(fetch("g2p/g2p_bart_en_us/config.json"))
    tensors = read_safetensors(fetch("g2p/g2p_bart_en_us/model.safetensors"))
    index, blobs, offset = {}, [], 0
    for name in sorted(tensors):
        # fp16 leaves the greedy decode unchanged (checked on 400 words).
        a = np.ascontiguousarray(tensors[name], dtype="<f2")
        index[name] = {"shape": list(a.shape), "offset": offset}
        blobs.append(a.tobytes())
        offset += a.size
    keys = (
        "d_model",
        "encoder_layers",
        "decoder_layers",
        "encoder_attention_heads",
        "decoder_attention_heads",
        "max_position_embeddings",
        "grapheme_chars",
        "phoneme_chars",
        "bos_token_id",
        "eos_token_id",
        "decoder_start_token_id",
        "pad_token_id",
        "scale_embedding",
        "activation_function",
    )
    manifest = {"config": {k: config[k] for k in keys}, "dtype": "float16", "tensors": index}
    write(os.path.join(out, prefix, "g2p_bart.bin"), b"".join(blobs))
    write(
        os.path.join(out, prefix, "g2p_bart.json"),
        json.dumps(manifest, ensure_ascii=False, indent=1).encode(),
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("lang")
    ap.add_argument("out")
    ap.add_argument("--prefix", help="asset subdirectory, default <lang>")
    ap.add_argument("--weights", choices=("int4", "int8"), default="int4", help="engine weight precision")
    ap.add_argument("--misaki-data", help="misaki/data directory (English only)")
    args = ap.parse_args()
    lang, prefix = args.lang, args.prefix or args.lang

    config = json.loads(fetch("config.json"))
    files = config["languages"][lang]
    model = files["weights_file"]
    print(f"{lang}: {model} -> engine weights, {args.weights}")
    fetch(model)
    weights = engine_export.fold(engine_export.read_safetensors(os.path.join(CACHE, model)))
    tensors, meta = engine_export.export(weights, args.weights)
    os.makedirs(os.path.join(args.out, prefix), exist_ok=True)
    engine_export.write_safetensors(os.path.join(args.out, prefix, "model.weights"), tensors, meta)

    voices = build_voices(lang, config, prefix, args.out)
    meta = {
        "architecture": "kitten2",
        "source": "KittenML/kitten-tts-2-pico (Apache-2.0)",
        "language": lang,
        "sample_rate": SAMPLE_RATE,
        "vocab": json.loads(fetch(config.get("vocab", "vocab.json"))),
        "end_token": END_TOKEN,
        "gap_seconds": GAP_SECONDS,
        "style_dim": 256,
        "style_rows": 510,
        "default_voice": voices[0]["key"],
        "voices": voices,
    }
    write(
        os.path.join(args.out, prefix, "metadata.json"),
        json.dumps(meta, ensure_ascii=False, indent=1).encode(),
    )

    if lang == "en":
        if not args.misaki_data:
            ap.error("English needs --misaki-data")
        build_english_g2p(prefix, args.out, args.misaki_data)


if __name__ == "__main__":
    main()
