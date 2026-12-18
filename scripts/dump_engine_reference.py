"""Dump per-block reference tensors of the upstream model for the Rust engine's tests.

Dev-time only: needs torch and the upstream Python package (see NOTICE), whose PyTorch definition of the model
is the reference. Noise is zeroed (the harmonic source's random initial phase and the Gaussian noise)
so the dumps are deterministic; the engine has the same switch.

    python scripts/dump_engine_reference.py <upstream>_en.safetensors config.json voices_en.npz OUT_DIR
"""

import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(__file__))
from export_engine_weights import fold, read_safetensors, write_safetensors  # noqa: E402

torch.randn_like = lambda x, *a, **k: torch.zeros_like(x)
_rand = torch.rand
torch.rand = lambda *a, **k: torch.zeros(*a, **{x: y for x, y in k.items() if x == "device"})

from kittenml.kittentts2_tiny.torch_model import TorchModel, _length_to_mask  # noqa: E402

CASES = {
    "short": [0, 50, 83, 54, 156, 57, 135, 16, 10, 0],
    "random": None,
}


def run(tm, tokens, style, speed=1.0):
    d_ = {}
    m = tm.net
    tok = torch.as_tensor([tokens], dtype=torch.long)
    st = torch.as_tensor(style.reshape(1, -1))
    sa, sp = st[:, :128], st[:, 128:]
    n = tok.shape[-1]
    il = torch.as_tensor([n])
    tmask = _length_to_mask(il)
    t_en = m.text_encoder(tok, il, tmask)
    d_["t_en"] = t_en[0]
    emb = m.bert.embeddings(input_ids=tok)
    d_["bert_emb"] = emb[0]
    bd = m.bert(tok, attention_mask=(~tmask).int())
    d_["bert"] = bd[0]
    d_en = m.bert_encoder(bd).transpose(-1, -2)
    d_["d_en"] = d_en[0]
    d = m.predictor.text_encoder(d_en, sp, il, tmask)
    d_["dur_enc"] = d[0]
    x, _ = m.predictor.lstm(d)
    d_["dur_lstm"] = x[0]
    dur = torch.sigmoid(m.predictor.duration_proj(x)).sum(-1) / float(speed)
    d_["dur"] = dur.reshape(-1)
    pr = torch.round(dur.reshape(-1)).clamp(min=1).long()
    d_["pr"] = pr.float()
    aln = torch.repeat_interleave(torch.eye(n), pr, dim=1)
    en = d.transpose(-1, -2) @ aln.unsqueeze(0)
    d_["en"] = en[0]
    sh, _ = m.predictor.shared(en.transpose(-1, -2))
    d_["shared"] = sh[0]
    F0, N = m.predictor.F0Ntrain(en, sp)
    d_["F0"], d_["N"] = F0.reshape(-1), N.reshape(-1)
    F0, N = F0.reshape(1, -1), N.reshape(1, -1)
    asr = t_en @ aln.unsqueeze(0)
    d_["asr"] = asr[0]
    dec = m.decoder
    f0c = dec.F0_conv(F0.unsqueeze(1))
    nc = dec.N_conv(N.unsqueeze(1))
    xx = torch.cat([asr, f0c, nc], axis=1)
    xx = dec.encode(xx, sa)
    d_["dec_encode"] = xx[0]
    asr_res = dec.asr_res(asr)
    res = True
    for i, block in enumerate(dec.decode):
        if res:
            xx = torch.cat([xx, asr_res, f0c, nc], axis=1)
        xx = block(xx, sa)
        d_[f"dec_decode{i}"] = xx[0]
        if block.upsample_type != "none":
            res = False
    g = dec.generator
    f0 = g.f0_upsamp(F0[:, None]).transpose(1, 2)
    har_source, _, _ = g.m_source(f0)
    har_source = har_source.transpose(1, 2).squeeze(1)
    d_["har_source"] = har_source[0]
    spec, phase = g.stft.transform(har_source)
    har = torch.cat([spec, phase], dim=1)
    d_["har"] = har[0]
    for i in range(g.num_upsamples):
        xx = F.leaky_relu(xx, negative_slope=0.1)
        xs_ = g.noise_convs[i](har)
        d_[f"gen_noise_conv{i}"] = xs_[0]
        xs_ = g.noise_res[i](xs_, sa)
        d_[f"gen_noise_res{i}"] = xs_[0]
        xx = g.ups[i](xx)
        if i == g.num_upsamples - 1:
            xx = g.reflection_pad(xx)
        d_[f"gen_up{i}"] = xx[0]
        xx = xx + xs_
        xs = None
        for j in range(g.num_kernels):
            r = g.resblocks[i * g.num_kernels + j](xx, sa)
            xs = r if xs is None else xs + r
        xx = xs / g.num_kernels
        d_[f"gen_stage{i}"] = xx[0]
    xx = F.leaky_relu(xx)
    xx = g.conv_post(xx)
    d_["gen_post"] = xx[0]
    mag = torch.exp(xx[:, : g.post_n_fft // 2 + 1, :])
    ph = torch.sin(xx[:, g.post_n_fft // 2 + 1 :, :])
    wav = g.stft.inverse(mag, ph)
    d_["wav"] = wav.reshape(-1)
    full, _ = tm(tokens, style, speed)
    assert np.allclose(full, d_["wav"].numpy(), atol=1e-4), "dump path differs from TorchModel"
    return {k: v.detach().float().numpy() for k, v in d_.items()}


def main(weights, config, voices, out):
    cfg = json.load(open(config))
    arch = next(v["architecture"] for v in cfg["models"].values())
    tm = TorchModel(arch, weights, device="cpu")
    folded = fold(read_safetensors(weights))
    for name, mod in tm.net.named_modules():
        if hasattr(mod, "weight_g"):
            w = torch._weight_norm(mod.weight_v, mod.weight_g, 0).detach().numpy()
            assert np.allclose(w, folded[name + ".weight"], atol=1e-6), name
    vz = np.load(voices)
    voice = vz[sorted(vz.keys())[0]]
    os.makedirs(out, exist_ok=True)
    rng = np.random.default_rng(0)
    CASES["random"] = [0] + [int(x) for x in rng.integers(1, 177, 60)] + [10, 0]
    for name, tokens in CASES.items():
        style = voice[min(len(tokens) - 1, 509)].astype(np.float32)
        with torch.no_grad():
            dump = run(tm, tokens, style)
        dump["tokens"] = np.array(tokens, np.float32)
        dump["style"] = style
        write_safetensors(os.path.join(out, f"{name}.ref"), dump)
        print(name, {k: v.shape for k, v in dump.items()})


if __name__ == "__main__":
    main(*sys.argv[1:5])
