# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#   "torch==2.5.1",
#   "torchaudio==2.5.1",
#   "numpy==2.0.2",
#   "onnx==1.23.2",
#   "onnxruntime>=1.31",
#   "einops==0.8.0",
#   "x-transformers==2.2.11",
#   "safetensors==0.6.2",
# ]
# ///
"""Export one MeanVC2 streaming variant from the upstream PyTorch files to ONNX.

Run:  uv run tools/export_onnx.py --upstream <MeanVC2 clone> --weights <dir> --variant fast --out models/fast

The graph wrappers (Fbank, DiTStep, Vocos) come from kiarina/meanvc2_onnx
(Apache-2.0), which exports the 120 ms variant only. This file adds:

- the variants with an 80 ms and a 40 ms block (see VARIANTS);
- relative positions in the decoder. The upstream decoder gets an absolute
  frame offset, and must drop its attention cache each 4000 frames (40 s) to
  keep the offset in range. The rotation it applies depends only on the
  distance between frames, so positions that start at the cache give the
  same result with no offset input and no cache drop;
- fixed shapes in the decoder. The attention cache has its full length from
  the first call, and a bias input masks the slots that hold no frames yet.
  The runtime then folds the attention mask and the position angles into
  constants;
- a longer past for the speech encoder. Upstream keeps 0.32 s of the encoder
  attention (0.16 s in balanced). The variants here keep 3.2 s, which costs no
  delay. Measured in clear with two voices: 8.4% and 8.5% word errors became
  7.0% and 6.5% for clean speech, and 34.3% became 28.9% for speakers with a
  strong accent. The cache length is a dynamic dimension, so the cache starts
  empty and the first seconds do not attend to frames of zeros;
- `meta.json`, so that the host reads the stream geometry and does not
  hard-code it.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn.functional as F
import torchaudio.compliance.kaldi as kaldi
from torch import nn

OPSET = 17

# The block is the audio that the host collects before each speech-encoder call.
# - balanced and clear are the two configurations that MeanVC2 was trained for.
# - fast and rich run the 160 ms encoder with one output frame for each call (the encoder is a
#   WeNet U2++ model, which accepts a different chunk length at run time). The block is then
#   40 ms. The encoder output moves away from the trained configuration a little, so the word
#   accuracy must be measured, not assumed.
VARIANTS = {
    # The 160 ms speech encoder with the 40 ms decoder, a pair that MeanVC2 does not ship. The
    # two encoders give features in the same space (cosine 0.94). Measured against the 80 ms
    # encoder in this variant: the same voice match (0.704 and 0.708) and fewer word errors
    # (7.9% against 9.1%). The same change in balanced gave 7.8% against 8.4%, which is in the
    # spread of the measurement, so balanced keeps the trained pair.
    "fast": {
        "asr": "fastu2pp_160ms.pt",
        "dit": "meanvc2_40ms_40ms.safetensors",
        "config": "src/config/config_40ms_40ms.json",
        "bn_window": 7,
        "bn_stride": 4,
        "required_cache": 80,
        "asr_offset_init": 80,
        "asr_offset_step": 1,
    },
    "balanced": {
        "asr": "fastu2pp_80ms.pt",
        "dit": "meanvc2_40ms_40ms.safetensors",
        "config": "src/config/config_40ms_40ms.json",
        "bn_window": 11,
        "bn_stride": 8,
        "required_cache": 80,
        "asr_offset_init": 80,
        "asr_offset_step": 2,
    },
    # The models of clear, with one encoder output frame for each call. The decoder still
    # waits for its 120 ms chunk, but no longer for the 160 ms encoder block.
    "rich": {
        "asr": "fastu2pp_160ms.pt",
        "dit": "meanvc2_120ms_40ms.safetensors",
        "config": "src/config/config_120ms_40ms.json",
        "bn_window": 7,
        "bn_stride": 4,
        "required_cache": 80,
        "asr_offset_init": 80,
        "asr_offset_step": 1,
    },
    "clear": {
        "asr": "fastu2pp_160ms.pt",
        "dit": "meanvc2_120ms_40ms.safetensors",
        "config": "src/config/config_120ms_40ms.json",
        "bn_window": 19,
        "bn_stride": 16,
        "required_cache": 80,
        "asr_offset_init": 80,
        "asr_offset_step": 4,
    },
}

# ASLP-lab/MeanVC2 on Hugging Face, revision 39cdd19522fe896c227da691314d9a0e3b995486.
SHA256 = {
    "fastu2pp_80ms.pt": "4338739bd13e0f7718276373e9547ce1f9aa02ec0867452860df9e837f90e4d2",
    "fastu2pp_160ms.pt": "9a372c1b7178f564a15da1cd36901d7d0c9081a2fabf53cb6cc0d971deca4928",
    "meanvc2_120ms_40ms.safetensors": "04ea21a4fb55400469e6004ae842c3e7f059f759e92946fb95123418cad5d818",
    "meanvc2_40ms_40ms.safetensors": "01caafec9a3991a5514df9412952d24ae3370406358a01e20e03df41f2f5d515",
    "vocos.pt": "df1f2ba9f7ac35c96832579421ee1ed913a68c3a1d2f8a6536739f902f194a93",
}


def verified(path: Path) -> Path:
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != SHA256[path.name]:
        raise SystemExit(f"{path.name}: SHA-256 is {digest}, expected {SHA256[path.name]}")
    return path


class Fbank(nn.Module):
    """Kaldi log-mel filterbank (25 ms window, 10 ms shift, 80 bins, 16 kHz) on frames the host has cut."""

    def __init__(self) -> None:
        super().__init__()
        n, padded = 400, 512
        window = torch.hann_window(n, periodic=False, dtype=torch.float64).pow(0.85)
        k = torch.arange(padded // 2 + 1, dtype=torch.float64)
        t = torch.arange(n, dtype=torch.float64)
        angle = 2 * math.pi * t[:, None] * k[None, :] / padded
        self.register_buffer("window", window.float())
        self.register_buffer("cos", torch.cos(angle).float())
        self.register_buffer("sin", (-torch.sin(angle)).float())
        mel, _ = kaldi.get_mel_banks(80, padded, 16000.0, 20.0, 0.0, 100.0, -500.0, 1.0)
        mel = F.pad(mel, (0, 1), mode="constant", value=0)
        self.register_buffer("mel", mel.t().contiguous().float())
        self.eps = torch.finfo(torch.float32).eps

    def forward(self, frames: torch.Tensor) -> torch.Tensor:
        x = frames - frames.mean(dim=1, keepdim=True)
        prev = torch.cat([x[:, :1], x[:, :-1]], dim=1)
        x = (x - 0.97 * prev) * self.window
        re = x @ self.cos
        im = x @ self.sin
        return torch.clamp((re * re + im * im) @ self.mel, min=self.eps).log()


class Gtm(nn.Module):
    def __init__(self, dit) -> None:
        super().__init__()
        self.gtm = dit.gtm

    def forward(self, spks):
        return self.gtm(spks)


def _rms(x, weight, eps):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * weight


def _rotate_half(x):
    shape = x.shape
    x = x.reshape(shape[0], shape[1], shape[2], -1, 2)
    return torch.stack((-x[..., 1], x[..., 0]), dim=-1).reshape(shape)


def _rope(t, cos, sin):
    n = t.shape[2]
    return t * cos[:, :, -n:, :] + _rotate_half(t) * sin[:, :, -n:, :]


class DiTStep(nn.Module):
    """One decoder evaluation with the attention cache as explicit inputs and outputs.

    All shapes are fixed, so that the runtime folds the attention mask and the position
    angles into constants. Each cache has its full length from the first call, and
    `cache_bias` is minus infinity for the cache slots that hold no frames yet.
    """

    def __init__(self, dit) -> None:
        super().__init__()
        self.dit = dit
        self.layers = []
        for block in dit.transformer_blocks:
            p = block.attn.processor
            self.layers.append((p.chunk_size, p.block_size, p.t_p, p.t_f))

    def _angles(self, positions):
        freqs = positions.to(torch.float32)[:, None] * self.dit.rotary_embed.inv_freq[None, :]
        freqs = torch.stack((freqs, freqs), dim=-1).reshape(1, 1, positions.shape[0], -1)
        return freqs.cos(), freqs.sin()

    def _attention(self, attn, layer, x, absolute, k_cache, v_cache, cache_bias=None):
        chunk, block, t_p, t_f = layer
        b = x.shape[0]
        q, k, v = attn.to_q(x), attn.to_k(x), attn.to_v(x)
        head_dim = k.shape[-1] // attn.heads
        q = q.view(b, -1, attn.heads, head_dim).transpose(1, 2)
        k = k.view(b, -1, attn.heads, head_dim).transpose(1, 2)
        v = v.view(b, -1, attn.heads, head_dim).transpose(1, 2)
        q = _rms(q, attn.q_norm.weight, attn.q_norm.eps)
        k = _rms(k, attn.k_norm.weight, attn.k_norm.eps)
        k = torch.cat([k_cache, k], dim=2)
        v = torch.cat([v_cache, v], dim=2)
        max_frames = (t_p + 1) * chunk
        new_k = k[:, :, :-block, :][:, :, -max_frames:, :]
        new_v = v[:, :, :-block, :][:, :, -max_frames:, :]
        seq = k.shape[2]
        cos, sin = absolute if absolute is not None else self._angles(torch.arange(seq))
        q = _rope(q, cos, sin)
        k = _rope(k, cos, sin)
        idx = torch.arange(seq)
        ci = torch.div(idx, chunk, rounding_mode="floor")
        qi, kj = ci[:, None], ci[None, :]
        prev = (kj >= (qi - t_p)) & (kj < qi)
        nxt = (kj == (qi + 1)) & ((idx % chunk)[None, :] < block * t_f)
        mask = ((qi == kj) | prev | nxt)[-q.shape[2] :, :]
        bias = torch.where(mask, torch.tensor(0.0), torch.tensor(float("-inf")))
        if cache_bias is not None:
            bias = bias + F.pad(cache_bias[:, :, :, -k_cache.shape[2] :], (0, x.shape[1]))
        w = q @ k.transpose(-2, -1) * (1.0 / math.sqrt(head_dim)) + bias
        out = (torch.softmax(w, dim=-1) @ v).transpose(1, 2).reshape(b, -1, attn.heads * head_dim)
        return attn.to_out[0](out), new_k, new_v

    def forward(self, x, t, r, cond, spks, k_mem, v_mem, cache_bias, *kv):
        d = self.dit
        absolute = None
        t_emb = d.t_time_embed(t) + d.r_time_embed(r)
        timbre = d.temporal_timbre(cond, k_mem, v_mem)
        spk = spks.unsqueeze(1).expand(-1, cond.shape[1], -1)
        h = d.input_embed(x, timbre, spk)
        new_kv = []
        for i, block in enumerate(d.transformer_blocks):
            norm, gate_msa, shift_mlp, scale_mlp, gate_mlp = block.attn_norm(h, emb=t_emb)
            a, nk, nv = self._attention(block.attn, self.layers[i], norm, absolute, kv[2 * i], kv[2 * i + 1], cache_bias)
            h = h + gate_msa.unsqueeze(1) * a
            norm = block.ff_norm(h) * (1 + scale_mlp[:, None]) + shift_mlp[:, None]
            h = h + gate_mlp.unsqueeze(1) * block.ff(norm)
            new_kv += [nk, nv]
        return (d.proj_out(d.norm_out(h, t_emb)), *new_kv)


class VocosBackbone(nn.Module):
    """The TorchScript Vocos backbone as an eager module with the same weights."""

    def __init__(self, scripted) -> None:
        super().__init__()
        sd = {k: v.detach().clone() for k, v in scripted.state_dict().items()}
        dim, mels, kernel = sd["embed.weight"].shape
        self.embed = nn.Conv1d(mels, dim, kernel, padding=kernel // 2)
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        inner = sd["convnext.0.pwconv1.weight"].shape[0]
        self.convnext = nn.ModuleList()
        for _ in range(len({k.split(".")[1] for k in sd if k.startswith("convnext.")})):
            block = nn.Module()
            block.dwconv = nn.Conv1d(dim, dim, 7, padding=3, groups=dim)
            block.norm = nn.LayerNorm(dim, eps=1e-6)
            block.pwconv1 = nn.Linear(dim, inner)
            block.pwconv2 = nn.Linear(inner, dim)
            block.gamma = nn.Parameter(torch.zeros(dim))
            self.convnext.append(block)
        self.final_layer_norm = nn.LayerNorm(dim, eps=1e-6)
        self.load_state_dict(sd, strict=True)

    def forward(self, x):
        x = self.embed(x)
        x = self.norm(x.transpose(1, 2)).transpose(1, 2)
        for b in self.convnext:
            y = b.dwconv(x).transpose(1, 2)
            y = b.pwconv2(F.gelu(b.pwconv1(b.norm(y))))
            x = x + (b.gamma * y).transpose(1, 2)
        return self.final_layer_norm(x.transpose(1, 2))


class Vocos(nn.Module):
    """Mel to waveform. The inverse STFT is written as matrix products and an overlap-add."""

    def __init__(self, vocos) -> None:
        super().__init__()
        self.backbone = VocosBackbone(vocos.backbone)
        w = vocos.head.out.weight
        self.out = nn.Linear(w.shape[1], w.shape[0])
        self.out.load_state_dict({"weight": w.detach().clone(), "bias": vocos.head.out.bias.detach().clone()})
        istft = vocos.head.istft
        assert istft.padding == "center"
        self.n_fft, self.hop = int(istft.n_fft), int(istft.hop_length)
        n = self.n_fft
        k = torch.arange(n // 2 + 1, dtype=torch.float64)
        t = torch.arange(n, dtype=torch.float64)
        angle = 2 * math.pi * k[:, None] * t[None, :] / n
        c = torch.full((n // 2 + 1, 1), 2.0, dtype=torch.float64)
        c[0] = c[-1] = 1.0
        window = istft.window.to(torch.float64)
        cr = c * torch.cos(angle) / n * window[None, :]
        ci = -c * torch.sin(angle) / n * window[None, :]
        ci[0] = ci[-1] = 0
        self.register_buffer("cr", cr.float())
        self.register_buffer("ci", ci.float())
        self.register_buffer("eye", torch.eye(n, dtype=torch.float32).unsqueeze(1))
        self.register_buffer("win_sq", (window**2).float().view(1, n, 1))

    def forward(self, mel):
        x = self.out(self.backbone(mel)).transpose(1, 2)
        mag, p = torch.chunk(x, 2, dim=1)
        mag = torch.clamp(torch.exp(mag), max=100.0)
        re = (mag * torch.cos(p)).transpose(1, 2)
        im = (mag * torch.sin(p)).transpose(1, 2)
        frames = (re @ self.cr + im @ self.ci).transpose(1, 2)
        y = F.conv_transpose1d(frames, self.eye, stride=self.hop)
        env = F.conv_transpose1d(self.win_sq.expand(1, self.n_fft, frames.shape[2]), self.eye, stride=self.hop)
        pad = self.n_fft // 2
        return y[:, 0, pad:-pad] / env[:, 0, pad:-pad]


def load_dit(upstream: Path, config: Path, weights: Path):
    sys.path.insert(0, str(upstream / "runtime"))
    from safetensors.torch import load_file
    from src.dit import DiT  # the upstream package is named `src`

    model = DiT(**json.loads(config.read_text())["model"])
    model.load_state_dict(load_file(str(weights)), strict=False)
    return model.float().eval()


def max_abs_difference(a, b) -> float:
    return float(np.abs(np.asarray(a, np.float64) - np.asarray(b, np.float64)).max())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--upstream", type=Path, required=True, help="clone of ASLP-lab/MeanVC2")
    parser.add_argument("--weights", type=Path, required=True, help="directory with the upstream weight files")
    parser.add_argument("--variant", choices=sorted(VARIANTS), required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    spec = VARIANTS[args.variant]
    args.out.mkdir(parents=True, exist_ok=True)

    asr = torch.jit.load(str(verified(args.weights / spec["asr"]))).eval()
    dit = load_dit(args.upstream, args.upstream / spec["config"], verified(args.weights / spec["dit"]))
    vocos = torch.jit.load(str(verified(args.weights / "vocos.pt"))).eval()
    depth = len(dit.transformer_blocks)
    heads = dit.transformer_blocks[0].attn.heads
    head_dim = dit.transformer_blocks[0].attn.inner_dim // heads
    step = DiTStep(dit).eval()
    chunk, block = step.layers[0][0], step.layers[0][1]
    frames = chunk + block

    def save(name, module, example, inputs, outputs, axes):
        path = args.out / f"{name}.onnx"
        with torch.inference_mode():
            torch.onnx.export(
                module, example, str(path), opset_version=OPSET, input_names=inputs, output_names=outputs,
                dynamic_axes=axes, do_constant_folding=True,
            )
        onnx.checker.check_model(str(path))
        print(f"[export] {path.name} {path.stat().st_size / 1e6:.1f} MB", flush=True)

    save("fbank", Fbank().eval(), (torch.randn(14, 400) * 3000,), ["frames"], ["fbank"],
         {"frames": {0: "n"}, "fbank": {0: "n"}})

    asr_example = (
        torch.randn(1, spec["bn_window"], 80),
        torch.tensor(spec["asr_offset_init"], dtype=torch.int64),
        torch.tensor(spec["required_cache"], dtype=torch.int64),
        torch.zeros(6, 4, spec["required_cache"], 128),
        torch.zeros(6, 1, 256, 8),
    )
    save("asr", asr, asr_example, ["xs", "offset", "required_cache_size", "att_cache", "cnn_cache"],
         ["bn", "new_att_cache", "new_cnn_cache"], {"att_cache": {2: "cached"}, "new_att_cache": {2: "kept"}})
    with torch.inference_mode():
        bn_per_call = int(asr(*asr_example)[0].shape[1])

    save("gtm", Gtm(dit).eval(), (torch.randn(1, 256),), ["spks"], ["k_mem", "v_mem"], None)

    kv_in = [name for i in range(depth) for name in (f"k_cache{i}", f"v_cache{i}")]
    kv_out = [f"new_{name}" for name in kv_in]
    cache_frames = [(t_p + 1) * c for c, _, t_p, _ in step.layers for _ in range(2)]
    max_cache = max(cache_frames)
    cache = [torch.randn(1, heads, n, head_dim) for n in cache_frames]
    dit_example = (torch.randn(1, frames, 80), torch.tensor([1.0]), torch.tensor([0.5]), torch.randn(1, frames, 256),
                   torch.randn(1, 256), torch.randn(1, 32, 256), torch.randn(1, 32, 256),
                   torch.zeros(1, 1, 1, max_cache), *cache)
    save("dit", step, dit_example, ["x", "t", "r", "cond", "spks", "k_mem", "v_mem", "cache_bias", *kv_in],
         ["u", *kv_out], None)

    save("vocos", Vocos(vocos).eval(), (torch.randn(1, 80, 14),), ["mel"], ["wav"],
         {"mel": {2: "frames"}, "wav": {1: "samples"}})

    # Each graph against the upstream module, and relative against absolute positions.
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    session = {n: ort.InferenceSession(str(args.out / f"{n}.onnx"), options, providers=["CPUExecutionProvider"])
               for n in ("fbank", "asr", "gtm", "dit", "vocos")}
    generator = torch.Generator().manual_seed(0)
    report = {}
    with torch.inference_mode():
        # The encoder check starts with an empty cache and continues until the cache is full.
        asr_calls = spec["required_cache"] // bn_per_call + 3
        wav = torch.randn(1, 400 + 160 * (spec["bn_stride"] * (asr_calls - 1) + spec["bn_window"]), generator=generator) * 0.1
        reference = kaldi.fbank(wav * 32768, frame_length=25, frame_shift=10, snip_edges=True, num_mel_bins=80,
                                energy_floor=0.0, dither=0.0, sample_frequency=16000)
        got = session["fbank"].run(None, {"frames": (wav[0] * 32768).unfold(0, 400, 160).numpy()})[0]
        report["fbank"] = max_abs_difference(got, reference.numpy())

        att, cnn = torch.zeros(6, 4, 0, 128), asr_example[4]
        o_att, o_cnn = att.numpy(), cnn.numpy()
        worst, offset = 0.0, spec["asr_offset_init"]
        for i in range(asr_calls):
            window = reference[i * spec["bn_stride"] : i * spec["bn_stride"] + spec["bn_window"]].unsqueeze(0)
            # The upstream model keeps the correct frames only when it gets the cache length after the call.
            keep = min(spec["required_cache"], att.shape[2] + bn_per_call)
            expected, att, cnn = asr(window, torch.tensor(offset), torch.tensor(keep), att, cnn)
            actual, o_att, o_cnn = session["asr"].run(None, {
                "xs": window.numpy(), "offset": np.array(offset, np.int64),
                "required_cache_size": np.array(keep, np.int64),
                "att_cache": o_att, "cnn_cache": o_cnn})
            assert o_att.shape == tuple(att.shape), (o_att.shape, tuple(att.shape))
            worst = max(worst, max_abs_difference(actual, expected.numpy()))
            offset += spec["asr_offset_step"]
        assert o_att.shape[2] == spec["required_cache"], o_att.shape
        report["asr_with_a_cache_that_grows"] = worst

        spk = torch.randn(1, 256, generator=generator)
        k_mem, v_mem = dit.gtm(spk)
        report["gtm"] = max_abs_difference(session["gtm"].run(None, {"spks": spk.numpy()})[0], k_mem.numpy())

        kv_reference = None
        kv = [np.zeros((1, heads, n, head_dim), np.float32) for n in cache_frames]
        cache_bias = np.full((1, 1, 1, max_cache), -np.inf, np.float32)
        worst = 0.0
        for i in range(12):
            x = torch.randn(1, frames, 80, generator=generator)
            cond = torch.randn(1, frames, 256, generator=generator)
            t, r = torch.tensor([1.0]), torch.tensor([0.5])
            expected, kv_reference = dit(x, t, r, cache=None, cond=cond, spks=spk, offset=chunk * i,
                                         is_inference=True, kv_cache=kv_reference, gtm_kv=(k_mem, v_mem))
            feed = {"x": x.numpy(), "t": t.numpy(), "r": r.numpy(), "cond": cond.numpy(), "spks": spk.numpy(),
                    "k_mem": k_mem.numpy(), "v_mem": v_mem.numpy(), "cache_bias": cache_bias, **dict(zip(kv_in, kv))}
            outputs = session["dit"].run(None, feed)
            kv = outputs[1:]
            cache_bias[..., max(0, max_cache - chunk * (i + 1)) :] = 0
            worst = max(worst, max_abs_difference(outputs[0], expected.numpy()))
        report["dit_fixed_cache_and_relative_positions_against_upstream"] = worst

        mel = torch.rand(1, 80, 14, generator=generator) * 0.8
        report["vocos"] = max_abs_difference(session["vocos"].run(None, {"mel": mel.numpy()})[0],
                                             vocos.decode(mel).numpy())

    from onnxruntime.quantization import QuantType, quantize_dynamic

    for name in ("asr", "dit"):  # the 8-bit vocoder decreased the sound quality from 3.19 to 2.94
        quantize_dynamic(str(args.out / f"{name}.onnx"), str(args.out / f"{name}.int8.onnx"),
                         weight_type=QuantType.QInt8, op_types_to_quantize=["MatMul", "Gemm"], per_channel=True)
        print(f"[int8] {name}.int8.onnx {(args.out / f'{name}.int8.onnx').stat().st_size / 1e6:.1f} MB", flush=True)

    meta = {
        "variant": args.variant,
        "sample_rate": 16000,
        "bn_window": spec["bn_window"],
        "bn_stride": spec["bn_stride"],
        "bn_per_call": bn_per_call,
        "required_cache": spec["required_cache"],
        "asr_offset_init": spec["asr_offset_init"],
        "asr_offset_step": spec["asr_offset_step"],
        "chunk_frames": chunk,
        "lookahead_frames": block,
        "dit_depth": depth,
        "dit_heads": heads,
        "dit_head_dim": head_dim,
        "dit_cache_frames": cache_frames,
        "max_abs_difference_from_upstream": report,
        "source": "ASLP-lab/MeanVC2@13acf84, weights ASLP-lab/MeanVC2@39cdd19 (Apache-2.0)",
    }
    (args.out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
