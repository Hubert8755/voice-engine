"""Measure the conversion quality on English speech (LibriSpeech test-clean).

For each configuration, 4 target voices and 12 source utterances from 4 other speakers
are converted through the streaming path. Three figures are reported:

- SIM: cosine similarity of the converted speech to held-out speech of the target,
  from a speaker-verification model that the engine does not use (WeSpeaker ResNet34).
  Real speech of the target scores about 0.88 here, and a different speaker about 0.11.
  <sv model> can be a list of models with commas between them. SIM is then the mean of the
  models, and the figure of each model follows. A result that all models show is not an
  effect of one model. Models with 80 filterbank bins as input are permitted (WeSpeaker,
  and the 3D-Speaker models CAM++ and ERes2Net from the sherpa-onnx project).
- source: the same similarity between the converted speech and the speech before conversion.
  A lower figure shows that less of the voice of the person who speaks stays.
- WER: word error rate of Whisper base.en on the converted speech. The sources score 2.2%.
  The errors of one utterance stop at its number of words. Without this limit, one utterance that the
  recognizer repeated 6 times moved the figure of 96 conversions from 14% to 20%.
- MOS: DNSMOS P.835 overall quality estimate (1 to 5). The sources score about 3.2.

Each configuration after the first also gets the difference of its SIM to the first one, with
a 95% interval from a bootstrap over the 48 conversions.
The same holds for the WER (in points). The file <config>.words.json in the out dir keeps the
recognized words and the errors of each conversion.

Run:  uv run --group eval bench/quality.py <audio dir> <sv model> <dnsmos model> <out dir> <config>...
A config is variant:steps:vocoder_context:precision[:option=value,...], for example
balanced:2:8:int8 or fast:2:8:int8:strength=1.0,predict_lookahead=false.
The options strength and memory_strength go to `Converter.set_voice`.
The options input_snr=<dB> and clip_snr=<dB> add pink noise to the source speech or to the
clip of the target voice. Other options go to the Converter.
Get the audio with bench/fetch_librispeech.py.

The option enroll=<seconds> or enroll=all measures the effect of more audio of the target. It
needs the audio from `bench/fetch_librispeech.py <folder> all`. The shortest recording session
of each target is then held out for the SIM figure, and the profile comes from the first
<seconds> of the other sessions. These SIM figures are lower than the default ones, because
the held-out speech comes from a different session than the profile.

The option learn=true gives each source utterance to `Converter.learn_speaker` before its
conversion, as `voice convert` does for a file. The option learn=warm gives 60 s of other
speech of the same person, as `voice live` has it after its first minute or from its stored
measurement. Without the option, the converter measures the person who speaks from the stream,
and each utterance is a new stream (the first seconds of the first `voice live` session).
"""
import json
import re
import sys
import time
from pathlib import Path

import kaldi_native_fbank as knf
import numpy as np
import onnxruntime as ort
import soundfile as sf
from faster_whisper import WhisperModel

from voice_engine import cpu
from voice_engine.cli import DEFAULT_STRENGTH, MODELS, SPEAKER_MODEL
from voice_engine.enroll import SpeakerEncoder, Voice, speech_segments, spread
from voice_engine.stream import Converter, session_options

cpu.lower_process_priority()  # a measurement of some minutes must not make the computer slow
TARGETS = [6930, 7176, 1221, 4446]
SOURCES = [1320, 8230, 237, 5683]

audio, sv_path, mos_path, out = Path(sys.argv[1]), sys.argv[2], sys.argv[3], Path(sys.argv[4])
configs = sys.argv[5:]
out.mkdir(parents=True, exist_ok=True)
meta = json.loads((audio / "meta.json").read_text())
by_speaker: dict[int, list[str]] = {}
for utterance in sorted(meta):
    by_speaker.setdefault(meta[utterance]["spk"], []).append(utterance)


def load(utterance: str) -> np.ndarray:
    samples, rate = sf.read(audio / f"{utterance}.flac", dtype="float32")
    assert rate == 16000
    return samples


judges = []  # (name, session, sample scale)
for path in sv_path.split(","):
    session = ort.InferenceSession(path, session_options(4), providers=["CPUExecutionProvider"])
    # The 3D-Speaker models take samples from -1 to 1. The WeSpeaker models take 16-bit values.
    unit_scale = session.get_modelmeta().custom_metadata_map.get("normalize_samples", "0") == "1"
    judges.append((Path(path).stem.split("_")[2 if "3dspeaker" in path else 0], session, 1.0 if unit_scale else 32768.0))
mos = ort.InferenceSession(mos_path, session_options(4), providers=["CPUExecutionProvider"])
asr = WhisperModel("base.en", device="cpu", compute_type="int8", cpu_threads=4)


def filterbank(samples: np.ndarray, scale: float) -> np.ndarray:
    options = knf.FbankOptions()
    options.frame_opts.dither = 0
    options.frame_opts.samp_freq = 16000
    options.mel_opts.num_bins = 80
    fbank = knf.OnlineFbank(options)
    fbank.accept_waveform(16000, (samples * scale).tolist())
    fbank.input_finished()
    features = np.stack([fbank.get_frame(i) for i in range(fbank.num_frames_ready)]).astype(np.float32)
    return features - features.mean(0, keepdims=True)


def identity(samples: np.ndarray) -> np.ndarray:
    """One row for each speaker model, each with length 1. The rows have zeros after the values of a shorter vector."""
    rows, features = np.zeros((len(judges), 512), np.float32), {}
    for row, (_, session, scale) in zip(rows, judges):
        if scale not in features:
            features[scale] = filterbank(samples, scale)
        vector = session.run(None, {session.get_inputs()[0].name: features[scale][None]})[0][0]
        row[: len(vector)] = vector / np.linalg.norm(vector)
    return rows


def similarity(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """The cosine similarity of two `identity` results, for each speaker model."""
    return (a * b).sum(axis=1)


def dnsmos(samples: np.ndarray) -> float:
    length = 144160
    while len(samples) < length:
        samples = np.concatenate((samples, samples))
    windows = [samples[i : i + length] for i in range(0, len(samples) - length + 1, 16000)]
    raw = mos.run(None, {"input_1": np.stack(windows).astype(np.float32)})[0][:, 2].mean()
    return float(np.polyval([-0.06766283, 1.11546468, 0.04602535], raw))


def word_errors(reference: str, hypothesis: str) -> tuple[int, int]:
    ref = re.sub(r"[^a-z' ]", " ", reference.lower()).split()
    hyp = re.sub(r"[^a-z' ]", " ", hypothesis.lower()).split()
    row = np.arange(len(hyp) + 1)
    for i in range(1, len(ref) + 1):
        previous, row[0] = row[0], i
        for j in range(1, len(hyp) + 1):
            current = min(row[j] + 1, row[j - 1] + 1, previous + (ref[i - 1] != hyp[j - 1]))
            previous, row[j] = row[j], current
    return int(row[len(hyp)]), len(ref)


def transcribe(samples: np.ndarray) -> str:
    # temperature=0 stops the fallback to random sampling, so the same audio always gives the same text.
    return " ".join(segment.text for segment in asr.transcribe(samples, beam_size=1, language="en", temperature=0.0)[0])


# Target voices: about 60 s of each speaker for enrollment, the rest held out.
def median_pitch(samples: np.ndarray) -> float:
    """Median pitch in Hz of the voiced frames (autocorrelation, 60 to 400 Hz)."""
    found = []
    for i in range(0, len(samples) - 640, 320):
        frame = samples[i : i + 640] * np.hanning(640)
        if np.sqrt((frame**2).mean()) < 0.01 * max(1e-9, np.abs(samples).max()) / 0.3:
            continue
        r = np.correlate(frame, frame, "full")[639:]
        r /= r[0] + 1e-9
        lag = 40 + int(np.argmax(r[40:267]))
        if r[lag] > 0.5:
            found.append(16000 / lag)
    return float(np.median(found)) if found else float("nan")


def with_noise(samples: np.ndarray, snr_db: float, seed: int) -> np.ndarray:
    """Add pink noise at a signal-to-noise ratio in dB. For tests of a noisy microphone or a noisy clip."""
    spectrum = np.fft.rfft(np.random.default_rng(seed).standard_normal(len(samples)))
    spectrum[1:] /= np.sqrt(np.arange(1, len(spectrum)))
    noise = np.fft.irfft(spectrum, len(samples))
    noise *= np.sqrt((samples**2).mean() / (noise**2).mean()) * 10 ** (-snr_db / 20)
    return (samples + noise).astype(np.float32)


def targets_from_first_utterances() -> tuple[dict, dict, dict, dict]:
    """(voices, centroid, pitch, clips): the first 60 s of each target for the profile, the rest held out."""
    voices, centroid, pitch, clips = {}, {}, {}, {}
    for target in TARGETS:
        clip, used = [], 0
        while sum(map(len, clip)) < 16000 * 60 and used < len(by_speaker[target]) - 3:
            clip.append(load(by_speaker[target][used]))
            used += 1
        pitch[target] = median_pitch(np.concatenate(clip))
        clips[target] = np.concatenate(clip)
        started = time.perf_counter()
        profile = out / f"voice_{target}.npz"  # runs in parallel use the same profiles
        if profile.exists():
            voices[target] = Voice.load(profile)
        else:
            voices[target] = SpeakerEncoder(SPEAKER_MODEL).enroll(np.concatenate(clip))
            voices[target].save(profile)
        centroid[target] = held_out_centroid(by_speaker[target][used:])
        v = voices[target]
        print(f"target {target}: enrolled {v.seconds_used:.0f} s in {time.perf_counter() - started:.1f} s, "
              f"{v.segments} segments, consistency {v.consistency:.3f}", flush=True)
    return voices, centroid, pitch, clips


def held_out_centroid(utterances: list[str]) -> np.ndarray:
    held_out = np.mean([identity(load(u)) for u in utterances], axis=0)
    return held_out / np.linalg.norm(held_out, axis=1, keepdims=True)


def targets_from_other_sessions(seconds: float | None) -> tuple[dict, dict, dict, dict]:
    """As above, but the shortest session of each target is held out, and the profile comes from
    the first `seconds` of the other sessions (None: all of them)."""
    voices, centroid, pitch, clips = {}, {}, {}, {}
    encoder = SpeakerEncoder(SPEAKER_MODEL)
    for target in TARGETS:
        sessions: dict[str, list[str]] = {}
        for utterance in by_speaker[target]:
            sessions.setdefault(utterance.split("-")[1], []).append(utterance)
        if len(sessions) < 2:
            sys.exit("The enroll option needs the audio from `bench/fetch_librispeech.py <folder> all`.")
        held = min(sessions.values(), key=len)
        clip = np.concatenate([load(u) for u in by_speaker[target] if u not in held])
        clips[target] = clip if seconds is None else clip[: int(seconds * 16000)]
        pitch[target] = median_pitch(np.concatenate([load(u) for u in held]))
        voices[target] = encoder.enroll(clips[target])
        centroid[target] = held_out_centroid(held)
        real = np.mean([similarity(centroid[target], identity(load(u))).mean() for u in by_speaker[target] if u not in held][:12])
        print(f"target {target}: {voices[target].seconds_used:.0f} s of speech, real speech of the other sessions "
              f"scores {real:.3f}", flush=True)
    return voices, centroid, pitch, clips


default_targets = targets_from_first_utterances()

sources = [(speaker, u) for speaker in SOURCES for u in by_speaker[speaker][:3]]
print(f"sources: MOS {np.mean([dnsmos(load(u)) for _, u in sources]):.2f}", flush=True)

def value(text: str) -> float | bool | str:
    if text in ("true", "false"):
        return text == "true"
    try:
        return float(text)
    except ValueError:
        return text


source_identity: dict[str, np.ndarray] = {}
first_sims = None
for config in configs:
    variant, steps, context, precision, *rest = config.split(":")
    options = dict(item.split("=") for item in rest[0].split(",")) if rest else {}
    options = {key: value(text) for key, text in options.items()}
    strength, memory_strength = options.pop("strength", DEFAULT_STRENGTH), options.pop("memory_strength", 1.0)
    input_snr, clip_snr, learn = options.pop("input_snr", None), options.pop("clip_snr", None), options.pop("learn", False)
    voices, centroid, pitch, clips = default_targets
    if "enroll" in options:
        amount = options.pop("enroll")
        voices, centroid, pitch, clips = targets_from_other_sessions(None if amount == "all" else float(amount))
    used = voices
    if clip_snr is not None:
        encoder = SpeakerEncoder(SPEAKER_MODEL)
        used = {t: encoder.enroll(with_noise(clips[t], clip_snr, t)) for t in TARGETS}
        print("  noisy clips: consistency " + " ".join(f"{used[t].consistency:.3f}" for t in TARGETS)
              + "  cosine to clean " + " ".join(f"{float(used[t].embedding @ voices[t].embedding / np.linalg.norm(used[t].embedding) / np.linalg.norm(voices[t].embedding)):.3f}" for t in TARGETS), flush=True)
    converter = Converter(MODELS / variant, int8=precision == "int8", steps=int(steps),
                          vocoder_context=int(context), threads=2, **options)
    sims, leaks, quality, errors, words, compute, duration, pitch_errors = [], [], [], 0, 0, 0.0, 0.0, []
    spoken = []  # for each conversion: the words that the recognizer gave and its errors
    known: dict[int, tuple] = {}  # what the converter knows about each source speaker (option learn=warm)
    for target in TARGETS:
        content = converter.content_mean(spread(speech_segments(clips[target]), 40)) if converter.content_shift else None
        converter.set_voice(used[target].embedding, strength, content, memory_strength)
        for speaker, utterance in sources:
            samples = np.concatenate((load(utterance), np.zeros(4000, np.float32)))
            if input_snr is not None:
                samples = with_noise(samples, input_snr, len(samples))
            if learn == "warm":
                if speaker not in known:
                    converter.learn_speaker(np.concatenate([load(u) for u in by_speaker[speaker][3:]])[: 16000 * 60])
                    known[speaker] = converter.speaker
                converter.speaker = known[speaker]
            elif learn:
                converter.learn_speaker(samples, complete=True)
            converter.reset()
            started = time.perf_counter()
            converted = converter.process(samples)
            compute += time.perf_counter() - started
            duration += len(samples) / 16000
            heard = identity(converted)
            sims.append(similarity(centroid[target], heard))
            if utterance not in source_identity:
                source_identity[utterance] = identity(load(utterance))
            leaks.append(similarity(source_identity[utterance], heard).mean())
            pitch_errors.append(12 * np.log2(median_pitch(converted) / pitch[target]))
            quality.append(dnsmos(converted))
            text = transcribe(converted)
            e, w = word_errors(meta[utterance]["text"], text)
            errors, words = errors + min(e, w), words + w  # the recognizer can repeat a sentence many times: one utterance counts its words at most
            spoken.append({"target": int(target), "utterance": utterance, "errors": min(e, w), "words": w, "text": text})
            if utterance == by_speaker[speaker][0] and speaker in (1320, 237):
                sf.write(out / f"{config.replace(':', '_')}_{speaker}_to_{target}.wav", converted, 16000)
    by_judge, sims = np.mean(sims, axis=0), np.mean(sims, axis=1)
    each = "" if len(judges) == 1 else " " + " ".join(f"{name} {x:.3f}" for (name, _, _), x in zip(judges, by_judge))
    line = (f"{config:18s} SIM {np.mean(sims):.3f} (min {np.min(sims):.3f}{each})  source {np.mean(leaks):.3f}  "
            f"WER {100 * errors / words:.2f}%  MOS {np.mean(quality):.2f}  RTF {compute / duration:.3f}  "
            f"pitch {np.nanmean(pitch_errors):+.2f} st (abs {np.nanmean(np.abs(pitch_errors)):.2f})")
    if first_sims is None:
        first_sims, first_spoken = sims, spoken
    else:
        difference, rng = sims - first_sims, np.random.default_rng(0)
        resampled = [difference[rng.integers(0, len(difference), len(difference))].mean() for _ in range(2000)]
        line += f"  SIM against the first {difference.mean():+.4f} [{np.percentile(resampled, 2.5):+.4f}, {np.percentile(resampled, 97.5):+.4f}]"
        more = np.array([[s["errors"] - f["errors"], s["words"]] for s, f in zip(spoken, first_spoken)], float)
        resampled = [100 * rows[:, 0].sum() / rows[:, 1].sum() for rows in (more[rng.integers(0, len(more), len(more))] for _ in range(2000))]
        line += f"  WER against the first {100 * more[:, 0].sum() / more[:, 1].sum():+.2f} [{np.percentile(resampled, 2.5):+.2f}, {np.percentile(resampled, 97.5):+.2f}]"
    print(line, flush=True)
    np.save(out / f"{config.replace(':', '_')}.detail.npy", np.array([sims, pitch_errors]))
    (out / f"{config.replace(':', '_')}.words.json").write_text(json.dumps(spoken))
