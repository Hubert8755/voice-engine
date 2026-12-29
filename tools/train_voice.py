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
#   "soundfile>=0.13",
# ]
# ///
"""Train the decoder on the recordings of one voice. This tool is an experiment.

Run:  uv run tools/train_voice.py "<name of the voice>"

The result is a second voice with the name "<name> (trained)". It has the same profile and its own
decoder, so you can select one voice and then the other and compare them. The first run downloads
PyTorch (200 MB). The training takes about 4 minutes, and about 5 minutes with 100 seconds of speech.

The tool reads the recordings that made the voice (at most 3 minutes), removes their noise, and gives
them the usual balance of low and high frequencies. The engine then converts the recordings to six
other voices (see `spoken_by_others`). The tool trains all the weights of the decoder for 120 to 200
steps (see `steps_for`) with the mean-flow loss that MeanVC2 learned with. It keeps 60% of the weight
change (see `mix`). Then it writes the decoder and the timbre model as ONNX files into
`voices/<name> (trained).trained/<variant>/`.

Measured results are in README.md, section "A trained copy of a voice".
"""
from __future__ import annotations

import argparse
import shutil
import sys
import tempfile
import time
import warnings
from pathlib import Path

import numpy as np
import torch
import torchaudio

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))
import export_onnx as ex  # noqa: E402
from voice_engine import cpu, library  # noqa: E402
from voice_engine.enroll import Voice, equalize, load_clip  # noqa: E402
from voice_engine.noise import NoiseFilter  # noqa: E402
from voice_engine.stream import SAMPLE_RATE, Converter, shift_between  # noqa: E402

UPSTREAM = ROOT / "models" / "_upstream"
MOST_SECONDS = 180
STEPS, MIX = 120, 0.6  # the least training steps; the part of the weight change that the result keeps (see `mix`)
LONG_STEPS = 200  # the most training steps (see `steps_for`)
SHORT_SECONDS, SHORT_MIX = 20, 0.4  # a voice with less speech than this keeps less of the weight change (see `mix`)
CROP, BATCH = 288, 8  # frames of 10 ms in one example; examples in one step
RATE, WARM_STEPS = 5e-5, 20
# The values of the upstream training: the part of the examples with one time, the part of the examples with no voice.
FLOW_RATIO, NO_VOICE = 0.75, 0.2
# The guidance scale. Upstream trained with 2.0. With the longer voice vector of the engine (`DEFAULT_STRENGTH`), the
# released decoder has a measured scale of 3. Measured together with `spoken_by_others`.
GUIDANCE = 3.0
OTHER_VOICES = Path(__file__).with_name("other_voices.npz")  # six speakers of VCTK: voice vectors and mean content frames (NOTICE)
OTHER_SECONDS, PIECE_SECONDS = 360, 60  # the most speech that the other voices speak; the longest piece for one voice
_FILTERS = torchaudio.functional.melscale_fbanks(513, 0.0, 8000.0, 80, SAMPLE_RATE, norm="slaney", mel_scale="slaney")
_WINDOW = torch.hann_window(640)


def mel_of(samples: torch.Tensor) -> torch.Tensor:
    """The mel frames that the decoder learned to make: [frames, 80], from -1 to 1."""
    spectrum = torch.stft(samples, 1024, hop_length=160, win_length=640, window=_WINDOW, center=True, pad_mode="constant",
                          return_complex=True).abs()
    level = 20 * torch.log10(torch.clamp(spectrum.T @ _FILTERS, min=10 ** (-115 / 20))) - 20
    return torch.clamp(2 * (level + 115) / 115 - 1, -1, 1)


def training_clips(voice: Voice) -> list[np.ndarray]:
    files = [Path(source) for source in voice.sources if Path(source).exists()]
    if not files:
        raise SystemExit("The recordings of this voice are not there. Make the voice again from its recordings.")
    share = MOST_SECONDS * SAMPLE_RATE // len(files)
    clips = [load_clip(file)[:share] for file in files]
    if voice.seconds_other:  # the recordings have a second person: the training gets the person of the profile only
        encoder = library.speaker_encoder()
        clips = [encoder.main_person(clip, voice.embedding) for clip in clips]
        library.release_speaker_encoder()
    noise = NoiseFilter(library.NOISE_MODEL)
    clips = [noise.process(clip) for clip in clips]
    return [clip.astype(np.float32) for clip in equalize(clips, 1.0)]


def mean_flow_loss(net, mel, content, vector, memory, generator) -> torch.Tensor:
    """The mean-flow loss of upstream. The decoder itself gives the result with no voice for the guidance."""
    batch = mel.shape[0]
    vector, memory = vector.expand(batch, -1), memory.expand(batch, -1)
    times = torch.sigmoid(torch.randn(batch, 2, generator=generator) - 0.4)
    t, r = times.max(1).values, times.min(1).values
    one_time = torch.zeros(batch, dtype=torch.bool)
    one_time[torch.randperm(batch, generator=generator)[: int(FLOW_RATIO * batch)]] = True
    r = torch.where(one_time, t, r)
    noise = torch.randn(mel.shape, generator=generator)
    t_, r_ = t[:, None, None], r[:, None, None]
    z, velocity = (1 - t_) * mel + t_ * noise, noise - mel
    with torch.no_grad():
        free = net(z, t, t, cache=None, cond=content, spks=vector, is_uncondition=True, gtm_kv=net.gtm(memory))[0]
    wanted = GUIDANCE * velocity + (1 - GUIDANCE) * free
    drop = torch.rand(batch, generator=generator) < NO_VOICE

    def call(z, t, r):
        return net(z, t, r, cache=None, cond=content, spks=vector, cfg_mask=drop, gtm_kv=net.gtm(memory))[0]

    u, change = torch.func.jvp(call, (z, t, r), (wanted, torch.ones_like(t), torch.zeros_like(r)))
    error = (u - (wanted - (t_ - r_) * change).detach()).pow(2).mean(-1)
    return (error / (error.detach() + 1e-3).sqrt()).mean()


def spoken_by_others(own: list[tuple], variant: str, front: Converter) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Examples where a different voice speaks the words of the recordings.

    In live use, the content frames come from the person at the microphone, and they keep a part of the voice
    of that person. Content frames from the recordings keep a part of the voice that the decoder must make.
    So the engine converts each piece of the recordings to other voices. The content frames of that speech,
    with the content shift of live use, go with the mel frames of the recording.

    Measured with 15 voices and 90 conversions, against a training on the recordings only with a guidance
    of 2: voice match 0.763 against 0.758 (difference 0.005, 95% interval 0.001 to 0.009), match with the
    speaker 0.160 against 0.175. A guidance of 3 with no other voices gave 0.759. Twelve voices in the place
    of six, and 240 steps, gave no more (5 voices). README.md, "A trained copy of a voice"."""
    bank = np.load(OTHER_VOICES)
    vectors = bank["vectors"]
    engine = Converter(library.MODELS / variant)
    key = f"content_{engine.content_key}"
    means = bank[key] if key in bank.files else [None] * len(vectors)
    seconds = sum(len(content) for _, content, _ in own) / 100
    turns = int(np.clip(round(OTHER_SECONDS / seconds), 1, len(vectors)))
    target, part = front.content_mean([clip for clip, _, _ in own]), library.shift_part(seconds)
    pieces = []
    for clip, _, mel in own:
        count = -(-len(mel) // (PIECE_SECONDS * 100))
        edges = [round(i * len(mel) / count) for i in range(count + 1)]
        pieces += [(clip[a * 160 : b * 160], mel[a:b]) for a, b in zip(edges, edges[1:]) if b - a >= CROP + 16]
    rows = []
    for number, (samples, mel) in enumerate(pieces):
        for turn in range(turns):
            voice = (number + turn) % len(vectors)
            engine.set_voice(vectors[voice], library.DEFAULT_STRENGTH, means[voice], content_weight=float(bank["content_weight"]))
            spoken = library.convert_samples(engine, samples).astype(np.float32)
            content = front.content_frames(spoken)
            frames = min(len(content), len(mel))
            try:
                content = content + shift_between(target, front.content_mean([spoken]), part)
            except ValueError:  # this piece has no speech
                frames = 0
            if frames >= CROP + 16:
                rows.append((torch.from_numpy(content[:frames]), mel[:frames]))
            print(f"The other voices speak the recordings: {number * turns + turn + 1} of {turns * len(pieces)}.", flush=True)
    return rows


def examples(clips: list[np.ndarray], variant: str) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """The (content frames, mel frames) of the recordings, and of the recordings with the words from other voices."""
    front = Converter(library.MODELS / variant, predict_lookahead=False)
    own = []
    for clip in clips:
        content, mel = torch.from_numpy(front.content_frames(clip)), mel_of(torch.from_numpy(clip))
        frames = min(len(content), len(mel))
        if frames >= CROP + 16:
            own.append((clip, content[:frames], mel[:frames]))
    if not own:
        raise SystemExit("The recordings are too short. The training needs 3 seconds or more of sound in one recording.")
    print(f"The training gets {sum(len(content) for _, content, _ in own) / 100:.0f} seconds of sound.", flush=True)
    return [(content, mel) for _, content, mel in own] + spoken_by_others(own, variant, front)


def train(net, data: list[tuple[torch.Tensor, torch.Tensor]], embedding: np.ndarray, steps: int) -> None:
    weights = torch.tensor([float(len(content) - CROP) for content, _ in data])
    vector = torch.from_numpy(np.asarray(embedding, np.float32)).reshape(1, 256)
    net.requires_grad_(True)
    optimizer = torch.optim.AdamW(net.parameters(), lr=RATE, weight_decay=0.0)
    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: min(1.0, (step + 1) / WARM_STEPS))
    generator, started = torch.Generator().manual_seed(0), time.perf_counter()
    for step in range(1, steps + 1):
        picked = torch.multinomial(weights, BATCH, replacement=True, generator=generator).tolist()
        starts = [int(torch.randint(0, len(data[i][0]) - CROP + 1, (1,), generator=generator)) for i in picked]
        content = torch.stack([data[i][0][s : s + CROP] for i, s in zip(picked, starts)])
        mel = torch.stack([data[i][1][s : s + CROP] for i, s in zip(picked, starts)])
        # The decoder of the engine gets the voice vector with the default strength, and the timbre model gets it as it is.
        loss = mean_flow_loss(net, mel, content, library.DEFAULT_STRENGTH * vector, vector, generator)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        optimizer.step()
        schedule.step()
        if step % 10 == 0 or step == steps:
            print(f"step {step} of {steps}, {time.perf_counter() - started:.0f} s", flush=True)
    net.requires_grad_(False)


def steps_for(seconds: float) -> int:
    """The training steps for a voice with `seconds` of speech: 2 for each second, not less than 120, not more than 200.

    More speech gives more examples, and the decoder then gains from more steps. Measured with 5 voices and 30
    conversions: with 60 seconds of speech, 240 steps gave a voice match of 0.748 against 0.744 with 120 steps (in
    the spread). With 100 seconds, 200 steps gave 0.766 against 0.754 (difference 0.012, 95% interval 0.007 to 0.017),
    and word errors of 22.9% against 24.0%."""
    return int(np.clip(round(2 * seconds), STEPS, LONG_STEPS))


def mix(net, start: dict[str, torch.Tensor], amount: float) -> None:
    """Move the trained weights back toward the start weights: start + amount * (trained - start).

    Measured with 6 voices and 36 conversions: 120 steps and an amount of 0.6 give the voice match of 40 steps
    with the full change (0.72, the standard decoder gives 0.64), and the quality estimate stays at 4.5 in the place of 4.2.

    With 10 seconds of speech, an amount of 0.6 loses words. Measured with 5 voices and 30 conversions, as the voice
    match, the word errors and the quality estimate: 0.630, 24.0% and 4.67 with no training, 0.676, 29.1% and 4.44
    with 0.6, 0.665, 25.6% and 4.59 with 0.4 (`SHORT_MIX`). 60 steps with 0.6 gave 0.679, 27.0% and 4.46."""
    state = net.state_dict()
    net.load_state_dict({name: start[name] + amount * (value - start[name]) if value.is_floating_point() else value
                         for name, value in state.items()})


def export(net, out: Path) -> None:
    """Write `dit.int8.onnx` and `gtm.onnx` in the form that `tools/export_onnx.py` gives them."""
    from onnxruntime.quantization import QuantType, quantize_dynamic

    step = ex.DiTStep(net).eval()
    depth, heads = len(net.transformer_blocks), net.transformer_blocks[0].attn.heads
    head_dim = net.transformer_blocks[0].attn.inner_dim // heads
    frames = step.layers[0][0] + step.layers[0][1]
    caches = [name for i in range(depth) for name in (f"k_cache{i}", f"v_cache{i}")]
    cache_frames = [(past + 1) * chunk for chunk, _, past, _ in step.layers for _ in range(2)]
    example = (torch.randn(1, frames, 80), torch.tensor([1.0]), torch.tensor([0.5]), torch.randn(1, frames, 256),
               torch.randn(1, 256), torch.randn(1, 32, 256), torch.randn(1, 32, 256),
               torch.zeros(1, 1, 1, max(cache_frames)), *[torch.randn(1, heads, count, head_dim) for count in cache_frames])
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as work, torch.inference_mode():
        torch.onnx.export(step, example, str(Path(work) / "dit.onnx"), opset_version=ex.OPSET,
                          input_names=["x", "t", "r", "cond", "spks", "k_mem", "v_mem", "cache_bias", *caches],
                          output_names=["u", *[f"new_{name}" for name in caches]], do_constant_folding=True)
        quantize_dynamic(str(Path(work) / "dit.onnx"), str(out / "dit.int8.onnx"), weight_type=QuantType.QInt8,
                         op_types_to_quantize=["MatMul", "Gemm"], per_channel=True)
        torch.onnx.export(ex.Gtm(net).eval(), (torch.randn(1, 256),), str(out / "gtm.onnx"), opset_version=ex.OPSET,
                          input_names=["spks"], output_names=["k_mem", "v_mem"], do_constant_folding=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("voice", help="the name of the voice, as the window shows it")
    parser.add_argument("--variant", choices=sorted(ex.VARIANTS), default="clear")
    parser.add_argument("--steps", type=int, help="the training steps; the default is from the seconds of speech")
    parser.add_argument("--mix", type=float, help="the part of the weight change that the result keeps, 0 to 1")
    parser.add_argument("--name", help='the name of the result; the default is "<voice> (trained)"')
    parser.add_argument("--live", action="store_true", help="a live voice is on: do not use the performance cores")
    args = parser.parse_args()
    warnings.filterwarnings("ignore")  # the export to ONNX gives many notes that are not about this tool
    cpu.lower_process_priority()
    if args.live:
        cpu.leave_performance_cores()
    torch.set_num_threads(6)
    torch.manual_seed(0)

    voice = library.load_voice(args.voice)
    name = library.clean_name(args.name) if args.name else library.trained_name(args.voice)
    spec = ex.VARIANTS[args.variant]
    net = ex.load_dit(UPSTREAM / "MeanVC2", UPSTREAM / "MeanVC2" / spec["config"], UPSTREAM / "weights" / spec["dit"])
    start = {name: value.clone() for name, value in net.state_dict().items()}
    print("The tool reads the recordings and removes their noise.", flush=True)
    train(net, examples(training_clips(voice), args.variant), voice.embedding, args.steps or steps_for(voice.seconds_person))
    mix(net, start, args.mix if args.mix is not None else SHORT_MIX if voice.seconds_person < SHORT_SECONDS else MIX)
    print("The tool writes the decoder.", flush=True)
    export(net, library.trained_path(name) / args.variant)
    if name != args.voice:
        shutil.copy2(library.profile_path(args.voice), library.profile_path(name))
    print(f"The voice '{name}' is ready. Start the window again, or select a different voice and then this one.", flush=True)


if __name__ == "__main__":
    main()
