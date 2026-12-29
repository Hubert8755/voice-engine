"""Voice profiles on the disk, and the work that the command line and the window share.

The functions here do not print and do not stop the program. They raise `ValueError` with a
sentence for the user.
"""
from __future__ import annotations

import os
import queue
import re
import shutil
import subprocess
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
MODELS = ROOT / "models"
VOICES = ROOT / "voices"
SPEAKER_MODEL = MODELS / "speaker" / "speaker.int8.onnx"
NOISE_MODEL = MODELS / "noise" / "gtcrn_simple.onnx"  # for tools/train_voice.py
DEFAULT_STRENGTH = 1.45  # measured optimum of the similarity to the target; see Converter.set_voice
ENOUGH_SPEECH_SECONDS = 120  # more speech than this changes the profile little; see enroll.MOST_SEGMENTS
VARIANTS = ("fast", "balanced", "rich", "clear")
# Segments for the mean content frame of a voice. The mean depends on the words, so it needs minutes of speech.
# Measured: 12 segments gave +0.004 of voice match, and 40 segments (5 minutes) gave +0.006.
_CONTENT_SEGMENTS = 40
_HALF_SHIFT_SECONDS = 30.0  # a voice from this much speech gets half of the content shift
# The live session keeps the measurement of your own voice between runs, so that the content shift is complete from the first word.
_SPEAKER_MEMORY_FRAMES = 15000  # 10 minutes of speech. More speech of a new person at the microphone than this replaces most of the stored mean
# The stored measurement is correct only for content frames that are made the same way. Format 2: the microphone
# sound has the automatic input level. Measured with `clear` and 3 speakers: without that level, a microphone peak
# of 0.1 moved the mean by 0.8 to 0.9, and a peak of 0.03 by 2.0 to 3.2. Two speakers are 3.8 to 4.5 apart.
_SPEAKER_FORMAT = 2
_NOT_IN_A_FILE_NAME = re.compile(r'[<>:"/\\|?*\x00-\x1f]')

Progress = Callable[[float, str], None]  # (the part that is done, from 0 to 1; what the work does now)


class Cancelled(Exception):
    """The user stopped the work."""


@dataclass(frozen=True)
class VoiceInfo:
    name: str
    path: Path
    seconds: float  # speech in the recordings of the voice
    sources: tuple[str, ...]  # the recordings, when the profile knows them


@dataclass
class Enrollment:
    voice: object  # enroll.Voice
    files: int
    skipped: list[str]  # files that FFmpeg cannot read
    seconds_taken: float


def installed_variants() -> list[str]:
    return [variant for variant in VARIANTS if (MODELS / variant / "meta.json").exists()]


def converter(variant: str = "fast", *, int8: bool = True, steps: int = 2, predict_lookahead: bool = True):
    from .stream import Converter

    model_dir = MODELS / variant
    if not (model_dir / "meta.json").exists():
        raise ValueError(f"{model_dir} has no models. See README.md, section 'Install'.")
    return Converter(model_dir, int8=int8, steps=steps, predict_lookahead=predict_lookahead)


def shift_part(seconds: float) -> float:
    """The part of the content shift for a voice from this much speech: see `Converter.set_voice`."""
    return seconds / (seconds + _HALF_SHIFT_SECONDS)


def use_voice(target, voice, strength: float = DEFAULT_STRENGTH) -> None:
    """Select the profile `voice` in the converter `target`."""
    weight = shift_part(voice.seconds_used)
    decoder = voice.trained / target.meta["variant"] if voice.trained else None
    if decoder is not None and not ((decoder / "dit.int8.onnx").exists() and (decoder / "gtm.onnx").exists()):
        decoder = None  # the voice has no trained decoder for this variant
    target.set_voice(voice.embedding, strength, voice.content.get(target.content_key), content_weight=weight, decoder=decoder)


_encoder = None  # the speaker encoder, while the work on new voices needs it
_encoder_wanted = False
_encoder_lock = threading.Lock()


def speaker_encoder():
    """The speaker encoder. It stays in the memory (approximately 400 MB) until `release_speaker_encoder`."""
    global _encoder, _encoder_wanted
    from .enroll import SpeakerEncoder

    if not SPEAKER_MODEL.exists():
        raise ValueError(f"{SPEAKER_MODEL} is not there. See README.md, section 'Install'.")
    _encoder_wanted = True
    with _encoder_lock:
        encoder = _encoder
        if encoder is None:
            encoder = SpeakerEncoder(SPEAKER_MODEL)
            if _encoder_wanted:  # not released while it loaded
                _encoder = encoder
        return encoder


def preload_speaker_encoder() -> None:
    """Load the speaker encoder in a thread of its own. The load takes 1.3 seconds, and a new voice is then ready that much earlier."""

    def load() -> None:
        try:
            speaker_encoder()
        except Exception:
            pass  # `enroll_files` gives the error

    if _encoder is None:
        threading.Thread(target=load, name="voice-encoder", daemon=True).start()


def release_speaker_encoder() -> None:
    """Give back the memory of the speaker encoder. It does not wait for a load that is in progress."""
    global _encoder, _encoder_wanted
    _encoder_wanted = False
    _encoder = None


def enroll_files(files: list[Path], progress: Progress | None = None, cancelled: Callable[[], bool] | None = None,
                 on_voice: Callable[[object], None] | None = None, first_variant: str = "") -> Enrollment:
    """Make the voice profile of the speech in `files`. A file that FFmpeg cannot read is skipped.

    `on_voice` gets a profile each time that there is a better one, so that the voice is usable immediately.
    The first profile comes from 8 seconds of speech and is ready in less than 1 second. Then come profiles from
    more of the speech, and the complete profile with the content mean for `first_variant`. The profile that the
    function gives back is the last one, with the content means for all the variants."""
    from .enroll import MOST_SEGMENTS, QUICK_HEAD_SECONDS, SegmentSample, load_clip

    if not files:
        raise ValueError("There are no audio files to enroll.")
    started = time.perf_counter()
    encoder = speaker_encoder()
    sources = [str(file) for file in files]
    each = -(-MOST_SEGMENTS // len(files))  # an equal share for each file, rounded up
    sample = SegmentSample(_CONTENT_SEGMENTS)
    skipped: list[str] = []
    errors: list[str] = []
    listen_part = 0.85  # the rest of the time is for the content means

    def check() -> None:
        if cancelled and cancelled():
            raise Cancelled

    def interim(voice) -> None:
        check()
        voice.sources = sources
        on_voice(voice)

    if on_voice:
        try:
            quick = encoder.quick(load_clip(files[0], QUICK_HEAD_SECONDS))
        except (ValueError, OSError):
            quick = None  # the work below reports a file that FFmpeg cannot read
        if quick is not None:
            interim(quick)

    def clips():
        for number, file in enumerate(files):
            check()
            if progress:
                progress(listen_part * number / len(files), f"Recording {number + 1} of {len(files)}: {file.name}")
            try:
                yield load_clip(file)
            except (ValueError, OSError) as failure:
                skipped.append(str(file))
                errors.append(str(failure))

    try:
        voice = encoder.enroll(clips(), segments_per_clip=each, on_segment=sample.add, on_interim=interim if on_voice else None,
                               on_step=check)
    except ValueError as failure:
        if len(skipped) == len(files):
            raise ValueError(errors[0] if len(files) == 1 else f"FFmpeg cannot read these files. The first error: {errors[0]}") from failure
        raise
    sources = voice.sources = [str(file) for file in files if str(file) not in skipped]
    variants = sorted(installed_variants(), key=lambda variant: variant != first_variant)  # `first_variant` first
    for number, variant in enumerate(variants):
        check()
        if progress:
            progress(listen_part + (1 - listen_part) * number / len(variants), "Learn how the voice speaks")
        target = converter(variant)
        if target.content_key not in voice.content:
            voice.content[target.content_key] = target.content_mean(sample.segments)
        if on_voice and number == 0 and len(variants) > 1:
            interim(voice)
    if progress:
        progress(1.0, "Done")
    return Enrollment(voice, len(files) - len(skipped), skipped, time.perf_counter() - started)


def profile_path(name: str) -> Path:
    return VOICES / f"{name}.npz"


def trained_path(name: str) -> Path:
    """The folder for the decoders that `tools/train_voice.py` makes for the voice `name`."""
    return VOICES / f"{name}.trained"


def clean_name(text: str) -> str:
    """`text` as a profile name: without the characters that a file name cannot have."""
    return _NOT_IN_A_FILE_NAME.sub(" ", text).strip(" .")[:60].strip(" .")


def free_name(wanted: str) -> str:
    """`wanted`, or `wanted 2`, `wanted 3`, ... when a profile has the name."""
    base = clean_name(wanted) or "voice"
    name, number = base, 1
    while profile_path(name).exists():
        number += 1
        name = f"{base} {number}"
    return name


def list_voices() -> list[VoiceInfo]:
    """The profiles in the voices folder, in alphabetical order. Files that are not a profile are not in the list."""
    from .enroll import Voice

    voices = []
    for path in sorted(VOICES.glob("*.npz"), key=lambda p: p.stem.lower()):
        if path.name.startswith("."):
            continue  # the measurement of the voice at the microphone
        try:
            voice = Voice.load(path)
        except Exception:
            continue
        voices.append(VoiceInfo(path.stem, path, voice.seconds_found, tuple(voice.sources)))
    return voices


# The window does not train a copy of a voice with less speech than this. Measured with clips of 10 seconds (9.4 to 10.0 seconds of speech): `mix` in tools/train_voice.py.
TRAIN_LEAST_SECONDS = 9.0


def can_train() -> bool:
    """`train_voice` needs the program `uv`."""
    return shutil.which("uv") is not None


def trained_name(name: str) -> str:
    """The name of the copy of the voice `name` that `tools/train_voice.py` makes."""
    return clean_name(f"{name} (trained)")


_TRAIN_STEP = re.compile(r"step (\d+) of (\d+)")
_TRAIN_OTHERS = re.compile(r"The other voices speak the recordings: (\d+) of (\d+)")
_OTHERS_PART = 0.3  # the part of the training time in which the other voices speak


def _stop_tool(process) -> None:
    """Stop the tool. `uv` starts Python as a second process, and on Windows that process continues when `uv` stops."""
    if os.name == "nt":
        subprocess.run(["taskkill", "/pid", str(process.pid), "/t", "/f"], capture_output=True,
                       creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    else:
        process.terminate()


def _read_lines(stream, lines: queue.Queue) -> None:
    for line in stream:
        lines.put(line)
    lines.put(None)


def train_voice(name: str, variant: str, progress: Progress | None = None, cancelled: Callable[[], bool] | None = None,
                beside_live: bool = False) -> str:
    """Train the decoder on the recordings of the voice `name`, and give the name of the new voice.

    `tools/train_voice.py` does the work in a process of its own, because it needs PyTorch and the engine does not.
    With `beside_live`, the tool does not use the performance cores, so that a live voice has no breaks."""
    uv = shutil.which("uv")
    if uv is None:
        raise ValueError("The training needs the program uv. Refer to README.md, section 'Install'.")
    command = [uv, "run", "--quiet", str(ROOT / "tools" / "train_voice.py"), name, "--variant", variant]
    if beside_live:
        command.append("--live")
    process = subprocess.Popen(command, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                               errors="replace", creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    # A thread reads the lines, so that a cancel command does not wait for the subsequent line of the tool.
    lines: queue.Queue = queue.Queue()
    threading.Thread(target=_read_lines, args=(process.stdout, lines), daemon=True).start()
    part, last = 0.0, ""
    while True:
        if cancelled and cancelled():
            _stop_tool(process)
            raise Cancelled
        try:
            line = lines.get(timeout=0.2)
        except queue.Empty:
            continue
        if line is None:
            break
        line = line.strip()
        if not line:
            continue
        last = line
        step, others = _TRAIN_STEP.match(line), _TRAIN_OTHERS.match(line)
        if step:
            part, line = _OTHERS_PART + (0.9 - _OTHERS_PART) * int(step[1]) / int(step[2]), f"Training: step {step[1]} of {step[2]}"
        elif others:
            part, line = _OTHERS_PART * int(others[1]) / int(others[2]), "The engine speaks the recordings in other voices"
        elif not line.startswith("The "):
            continue  # a note of a library, not a line of the tool
        if progress:
            progress(part, line)
    if process.wait() != 0:
        raise ValueError(last or "The training stopped on an error.")
    return trained_name(name)


def load_voice(name: str):
    from .enroll import Voice

    path = profile_path(name)
    if not path.exists():
        raise ValueError(f"There is no voice with the name '{name}'.")
    return Voice.load(path)


def rename_voice(name: str, new_name: str) -> str:
    """Give the profile `name` the name `new_name`. Return the name that the profile has now."""
    new_name = clean_name(new_name)
    if not new_name:
        raise ValueError("The name is empty.")
    if new_name.lower() == name.lower() and new_name != name:
        profile_path(name).rename(profile_path(new_name))  # only the capital letters change
        _move_trained(name, new_name)
        return new_name
    if new_name == name:
        return name
    if profile_path(new_name).exists():
        raise ValueError(f"A voice with the name '{new_name}' is there already.")
    profile_path(name).rename(profile_path(new_name))
    _move_trained(name, new_name)
    return new_name


def _move_trained(name: str, new_name: str) -> None:
    if trained_path(name).is_dir():
        trained_path(name).rename(trained_path(new_name))


def delete_voice(name: str) -> None:
    profile_path(name).unlink(missing_ok=True)
    if trained_path(name).is_dir():
        shutil.rmtree(trained_path(name), ignore_errors=True)


def _speaker_file(target) -> Path:
    return VOICES / f".speaker-{target.content_key}.npz"


def load_speaker(target) -> None:
    """Give the converter the measurement of the voice at the microphone from the runs before."""
    file = _speaker_file(target)
    if file.exists():
        data = np.load(file)
        if "format" in data and int(data["format"]) == _SPEAKER_FORMAT:  # an older measurement would give a wrong shift
            target.speaker = (data["total"], int(data["count"]), 0.0)  # no peak: the microphone level can be different today
            target.input_level = float(data["level"]) if "level" in data else 0.0


def save_speaker(target) -> None:
    total, count, _ = target.speaker
    if not count:
        return
    if count > _SPEAKER_MEMORY_FRAMES:
        total, count = total * (_SPEAKER_MEMORY_FRAMES / count), _SPEAKER_MEMORY_FRAMES
    file = _speaker_file(target)
    file.parent.mkdir(parents=True, exist_ok=True)
    np.savez(file, total=total, count=count, format=_SPEAKER_FORMAT, level=target.speech_level)


def forget_speaker() -> None:
    """Remove the stored measurements of the voice at the microphone. Use it when a different person speaks."""
    for file in VOICES.glob(".speaker-*.npz"):
        file.unlink(missing_ok=True)


def convert_samples(target, samples: np.ndarray, progress: Progress | None = None,
                    cancelled: Callable[[], bool] | None = None, keep_speaker: bool = False) -> np.ndarray:
    """Convert a full recording (16 kHz). The converter gets all of it first, so the content shift is complete from the first word.

    `keep_speaker`: the person in the recording is the person at the microphone, so the converter keeps the
    measurement for the live session. Without it, the converter gets back the measurement that it had."""
    from .stream import SAMPLE_RATE

    before, level = target.speaker, target.input_level
    if not keep_speaker:
        target.input_level = 0.0  # the recording does not have the level of the microphone
    target.reset()
    target.learn_speaker(samples, complete=True)
    # Silence at the end pushes the last words through the model delay.
    padded = np.concatenate((samples, np.zeros(target.latency_samples + target.hop_samples, np.float32)))
    pieces = []
    try:
        for start in range(0, len(padded), SAMPLE_RATE):  # the result does not depend on the size of the pieces
            if cancelled and cancelled():
                raise Cancelled
            if progress:
                progress(start / len(padded), "Convert")
            pieces.append(target.process(padded[start : start + SAMPLE_RATE]))
    finally:
        if not keep_speaker:
            target.speaker = before
        target.input_level = target.speech_level if keep_speaker else level
        target.reset()
    return np.concatenate(pieces) if pieces else np.zeros(0, np.float32)
