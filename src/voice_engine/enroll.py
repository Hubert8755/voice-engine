"""Make a voice profile from a clip of the target speaker.

The speaker encoder (WavLM-Large with an ECAPA-TDNN head, CC BY-SA 3.0) gives
one 256-value vector for a piece of speech. The decoder was trained with one
vector for each utterance, so a one-minute clip is cut into utterance-size
segments and the vectors are averaged.

Measured on LibriSpeech (4 target voices, 12 source utterances each), as the
similarity of the converted speech to held-out speech of the target:

    first 10 s of the clip       0.688
    all 60 s in one piece        0.710
    60 s as averaged segments    0.723

Segments are also faster, because the encoder time grows faster than the
length of its input.

More audio gives a better vector. See MOST_SEGMENTS for the figures and for the
limit on the audio that the encoder gets.
"""
from __future__ import annotations

import shutil
import subprocess
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import onnxruntime as ort
import soundfile as sf

from .dsp import Downsampler
from .stream import SAMPLE_RATE, session_options

_FRAME = 320  # 20 ms
_SEGMENT_SECONDS = (6.0, 10.0)  # a segment ends at the quietest frame in this range
_SHORTEST_SEGMENT_SECONDS = 3.0
_SILENCE_BELOW_PEAK_DB = 40.0
_KEEP_SILENCE_FRAMES = 10  # 0.2 s of each pause stays, so that words do not touch
# A segment whose vector points away from the others is a different speaker, music or noise.
_OUTLIER_COSINE = 0.6  # measured: segments of one speaker 0.79 or more, of two speakers 0.19 or less
_SILENCE_FLOOR_DB = -60.0  # a clip that is quieter than this in all frames has no speech
# A clip can have the speech of two persons (an interview, a call). The outlier rule above removes a segment only when
# all of it is the second person. `SpeakerEncoder.keep_main_person` cuts such a clip into short windows, divides the
# windows into two groups, and keeps the group with more windows. README.md, "A clip with two persons", has the figures.
_WINDOW_SECONDS = 2.0
# Measured with 64 clips of one person and 60 clips with a second person (15% to 45% of the speech):
#   the farthest segment of a clip, as its cosine to the median: one person 0.78 or more for 54 of 64 clips,
#   a second person with 30% or more of the speech 0.81 or less;
#   the cosine of the mean vectors of the two groups of windows: 0.31 or less with a second person.
_EXAMINE_BELOW = 0.80  # a clip is examined when one of its segments is this far from the median of its segments
_SAME_PERSON_COSINE = 0.45  # the two groups are one person when their mean vectors are this near
_LEAST_OTHER_SHARE = 0.06  # a smaller group with less than this part of the windows is noise, not a person
# The profile gets better with more segments, with a limit. Measured as the cosine of the profile
# to the vector of a recording session that the profile did not get (4 speakers):
#     1 segment 0.819, 2: 0.859, 4: 0.883, 8: 0.896, 16: 0.903, 32: 0.906
# The curve follows 0.909 - 0.10 / segments, so 100 segments are 0.001 below the limit.
# Where the segments come from is more important than their number. The similarity of the
# converted speech to that held-out session (bench/quality.py, option enroll):
#     the first 60 s of one session                    0.657
#     the first 180 s                                  0.668
#     all 5 minutes, from 1 or 2 sessions              0.682
#     60 s as 8 segments spread across those minutes   0.684
# So each file gives an equal share of the segments, spread across its length.
# The mean of unit vectors, the median, a mean weighted by length, and a mean without the
# farthest 10% to 50% of the segments all gave the same result as the mean (0.903 to 0.906).
MOST_SEGMENTS = 100
# A new voice must be usable immediately, so the first profile comes from little speech and better profiles follow.
# Measured with 18 persons with many accents, as the cosine of the profile to the profile of 60 s of other speech
# of the person, and the encoder time:
#     the first 3 s of speech 0.732 (0.2 s), 5 s 0.801 (0.3 s), one segment of 6 to 10 s 0.840 (0.5 s),
#     2 pieces of 2.5 s 0.809, the first 20 s 0.906 (1.3 s), all 60 s 0.944 (4.4 s)
QUICK_HEAD_SECONDS = 20.0  # `SpeakerEncoder.quick` gets this much of the start of the first recording
_QUICK_PIECES, _QUICK_SECONDS = 2, 4.0  # and uses the start of this many of its segments, with this much speech of each
_INTERIM_AT = frozenset((3, 8, 20, 50))  # `SpeakerEncoder.enroll` gives a profile when it has this many segments
# The usual names of audio and video files. FFmpeg reads more types than these: is_media also looks at the first bytes.
MEDIA_SUFFIXES = frozenset(
    ".3g2 .3gp .aac .ac3 .aif .aifc .aiff .amr .ape .asf .au .avi .caf .flac .flv .m4a .m4b .m4r .m4v .mka .mkv .mov "
    ".mp2 .mp3 .mp4 .mpeg .mpg .mpga .mts .oga .ogg .ogv .opus .spx .tta .w64 .wav .weba .webm .wma .wmv .wv".split())
_MEDIA_STARTS = (b"ID3", b"fLaC", b"OggS", b"FORM", b"caff", b"#!AMR", b".snd", b"\x1aE\xdf\xa3", b"wvpk", b"MAC ", b"0&\xb2u")
_MPEG_SECOND_BYTES = frozenset((0xE2, 0xE3, 0xF1, 0xF2, 0xF3, 0xF9, 0xFA, 0xFB))  # MP3 frames and AAC frames with no container


@dataclass
class Voice:
    embedding: np.ndarray  # [256]
    seconds_used: float  # speech in the segments that made the profile
    segments: int
    consistency: float  # mean cosine of the segment vectors to their average; 1.0 is identical
    seconds_found: float = 0.0  # all the speech in the audio; more than seconds_used when there is a limit
    # The mean content frame of the voice for each speech encoder configuration (`Converter.content_key`).
    content: dict[str, np.ndarray] = field(default_factory=dict)
    sources: list[str] = field(default_factory=list)  # the files that made the profile, so that more files can be added later
    # The folder with the decoders that `tools/train_voice.py` made for this voice, one folder for each variant.
    # It has the name of the profile with `.trained` at the end. The profile file does not contain it.
    trained: Path | None = None
    seconds_other: float = 0.0  # speech of a second person that the profile did not get (see `keep_main_person`)

    @property
    def seconds_person(self) -> float:
        """The speech of the person of the profile in the audio: all the speech without the second person."""
        return self.seconds_found - self.seconds_other

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, embedding=self.embedding, seconds_used=self.seconds_used, segments=self.segments,
                 consistency=self.consistency, seconds_found=self.seconds_found, seconds_other=self.seconds_other,
                 sources=np.array(self.sources, dtype=str),
                 **{f"content_{key}": mean for key, mean in self.content.items()})

    @classmethod
    def load(cls, path: Path) -> "Voice":
        data = np.load(path)
        found = float(data["seconds_found"]) if "seconds_found" in data else float(data["seconds_used"])
        content = {name.removeprefix("content_"): data[name] for name in data.files if name.startswith("content_")}
        sources = [str(source) for source in data["sources"]] if "sources" in data else []
        trained = path.with_suffix(".trained")
        other = float(data["seconds_other"]) if "seconds_other" in data else 0.0
        return cls(data["embedding"], float(data["seconds_used"]), int(data["segments"]), float(data["consistency"]), found,
                   content, sources, trained if trained.is_dir() else None, other)


def is_media(path: Path) -> bool:
    """True for an audio or video file: the name tells it, or the first bytes of a file with a different name."""
    if path.suffix.lower() in MEDIA_SUFFIXES:
        return True
    try:
        with path.open("rb") as file:
            head = file.read(12)
    except OSError:
        return False
    if head[:4] in (b"RIFF", b"RF64"):
        return head[8:12] in (b"WAVE", b"AVI ")
    return head.startswith(_MEDIA_STARTS) or head[4:8] == b"ftyp" or (len(head) > 1 and head[0] == 0xFF and head[1] in _MPEG_SECOND_BYTES)


def clip_files(paths: list[Path]) -> list[Path]:
    """The files that `paths` name. A folder gives all the audio and video files in it and below it."""
    files: list[Path] = []
    for path in paths:
        if path.is_dir():
            files += sorted(p for p in path.rglob("*") if p.is_file() and is_media(p))
        else:
            files.append(path)
    return files


def load_clip(path: Path, seconds: float | None = None) -> np.ndarray:
    """Read an audio or video file as 16 kHz mono samples. With `seconds`, read only that much of its start.

    FFmpeg reads all formats when it is installed. Without FFmpeg, only WAV,
    FLAC and OGG files at 16 kHz or 48 kHz are read.
    """
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        limit = ["-t", str(seconds)] if seconds else []
        command = [ffmpeg, "-v", "error", "-nostdin", *limit, "-i", str(path), "-ac", "1", "-ar", str(SAMPLE_RATE),
                   "-f", "f32le", "-"]
        result = subprocess.run(command, capture_output=True, check=False)
        if result.returncode != 0:
            raise ValueError(f"FFmpeg cannot read {path}: {result.stderr.decode(errors='replace').strip()}")
        return np.frombuffer(result.stdout, np.float32).copy()
    try:
        samples, rate = sf.read(path, dtype="float32", always_2d=True)
    except sf.LibsndfileError as failure:
        raise ValueError(f"Install FFmpeg to read {path}. Without FFmpeg, the engine reads only WAV, FLAC and OGG files.") from failure
    samples = samples.mean(axis=1)
    if seconds:
        samples = samples[: int(seconds * rate)]
    if rate == SAMPLE_RATE:
        return samples
    if rate == 3 * SAMPLE_RATE:
        return Downsampler(3).process(samples)
    raise ValueError(f"{path} has a sample rate of {rate} Hz. Install FFmpeg, or supply a 16 kHz or 48 kHz file.")


def speech_segments(samples: np.ndarray) -> list[np.ndarray]:
    """Remove the long pauses, then cut the speech into utterance-size segments at quiet points."""
    frames = samples[: len(samples) // _FRAME * _FRAME].reshape(-1, _FRAME)
    if len(frames) == 0:
        return []
    level = 10 * np.log10((frames**2).mean(axis=1) + 1e-12)
    speech = level > max(np.percentile(level, 95) - _SILENCE_BELOW_PEAK_DB, _SILENCE_FLOOR_DB)
    if not speech.any():
        return []
    # Keep a frame if speech is near it. This keeps short pauses and drops long ones.
    spread = np.convolve(speech, np.ones(2 * _KEEP_SILENCE_FRAMES + 1), mode="full")
    near = spread[_KEEP_SILENCE_FRAMES : _KEEP_SILENCE_FRAMES + len(speech)] > 0
    frames, level = frames[near], level[near]

    shortest, longest = (int(seconds * SAMPLE_RATE / _FRAME) for seconds in _SEGMENT_SECONDS)
    minimum = int(_SHORTEST_SEGMENT_SECONDS * SAMPLE_RATE / _FRAME)
    segments, start = [], 0
    while len(frames) - start > longest:
        cut = start + shortest + int(np.argmin(level[start + shortest : start + longest]))
        segments.append(frames[start:cut].reshape(-1))
        start = cut
    rest = frames[start:].reshape(-1)
    if len(frames) - start >= minimum or not segments:
        segments.append(rest)
    else:
        segments[-1] = np.concatenate((segments[-1], rest))
    return [segment for segment in segments if len(segment) >= minimum * _FRAME] or segments


# The mean long-term spectrum of the speech of 34 LibriSpeech voices: dB at steps of 125 Hz from 0 Hz to 8000 Hz,
# smooth across 470 Hz, with a mean of 0 dB from 300 Hz to 3000 Hz.
_SPEECH_SPECTRUM = (
    4.8, 7.3, 9.6, 12.8, 11.9, 10.5, 8.0, 5.4, 3.5, 2.2, 1.2, 0.6, -0.0, -0.6, -1.5, -2.6, -3.9, -5.1, -6.0, -6.6, -7.1, -7.5,
    -7.9, -8.3, -8.6, -8.8, -9.1, -9.5, -9.7, -9.9, -10.0, -10.2, -10.5, -10.9, -11.3, -11.8, -12.3, -12.7, -13.1, -13.4, -13.7,
    -14.1, -14.5, -14.9, -15.4, -15.7, -15.9, -16.0, -16.1, -16.4, -16.9, -17.7, -18.4, -18.9, -19.4, -20.0, -20.8, -21.9, -23.0,
    -23.8, -24.5, -25.1, -25.6, -25.9, -26.1,
)
_EQ_FFT, _EQ_HOP = 512, 256
_EQ_WINDOW = np.hanning(_EQ_FFT).astype(np.float32)
_EQ_MEAN = np.interp(np.arange(_EQ_FFT // 2 + 1) * SAMPLE_RATE / _EQ_FFT, np.arange(len(_SPEECH_SPECTRUM)) * 125.0, _SPEECH_SPECTRUM)
_EQ_LEVEL_BINS = slice(300 * _EQ_FFT // SAMPLE_RATE, 3000 * _EQ_FFT // SAMPLE_RATE)
_EQ_LIMIT_DB = 15.0
EQUALIZE = 1.0  # the part of the difference to the mean spectrum that the equalizer removes


def _stft(samples: np.ndarray) -> np.ndarray:
    frames = 1 + (len(samples) - _EQ_FFT) // _EQ_HOP
    return np.fft.rfft(samples[np.arange(frames)[:, None] * _EQ_HOP + np.arange(_EQ_FFT)[None]] * _EQ_WINDOW, axis=1)


def _smooth(values: np.ndarray, width: int) -> np.ndarray:
    ones = np.ones(width)
    return np.convolve(values, ones, mode="same") / np.convolve(np.ones(len(values)), ones, mode="same")


def equalize(segments: list[np.ndarray], amount: float = EQUALIZE) -> list[np.ndarray]:
    """Move the long-term spectrum of the speech in `segments` toward the mean spectrum of many voices.

    A telephone, a messenger or a cheap microphone changes the balance of low and high frequencies.
    The speaker encoder hears this balance as a part of the voice, and the converted speech gets it too.
    Measured with clips of 20 s (8 voices that the selection of the amount did not use, 32 conversions
    for each figure), as the voice match with no equalizer, with half of the difference removed and
    with 70% removed:

        clean clip                                            0.701  0.707  0.707
        frequency balance of a messenger recording, with AAC  0.684  0.696  0.701
        dull microphone (-5 dB for each octave), with AAC     0.691  0.704  0.699

    The quality estimate (NISQA) of the messenger case went from 4.46 to 4.56.

    Half of the difference against all of it, with `clear`, 16 voices and 64 conversions for each
    figure, as the voice match and NISQA:

        clean clip                                            0.719 4.73   0.718 4.76
        frequency balance of a messenger recording, with AAC  0.705 4.70   0.709 4.74
        dull microphone, with AAC                             0.703 4.67   0.706 4.71

    One real messenger recording of 21 s went from 4.51 to 4.62, and its word errors from 5.6% to 4.7%
    (444 words). An amount that follows the size of the difference (half below 4 dB RMS, all above
    8 dB) gave no more than the full amount. One filter is made for all the segments of a clip, so
    the differences between the sounds stay."""
    if not amount:
        return segments
    power = np.zeros(_EQ_FFT // 2 + 1)
    for segment in segments:
        if len(segment) >= _EQ_FFT:
            power += (np.abs(_stft(segment)) ** 2).sum(axis=0)
    if not power.any():
        return segments
    shape = _smooth(10 * np.log10(power + 1e-12), 15)
    difference = shape - shape[_EQ_LEVEL_BINS].mean() - _EQ_MEAN
    gain = 10 ** (np.clip(_smooth(-amount * difference, 5), -_EQ_LIMIT_DB, _EQ_LIMIT_DB) / 20)
    out = []
    for segment in segments:
        if len(segment) < _EQ_FFT:
            out.append(segment)
            continue
        filtered, weight = np.zeros(len(segment)), np.zeros(len(segment))
        for number, frame in enumerate(np.fft.irfft(_stft(segment) * gain, _EQ_FFT, axis=1)):
            start = number * _EQ_HOP
            filtered[start : start + _EQ_FFT] += frame * _EQ_WINDOW
            weight[start : start + _EQ_FFT] += _EQ_WINDOW**2
        out.append((filtered / np.maximum(weight, 1e-3)).astype(np.float32))
    return out


class SpeakerEncoder:
    equalize_amount = EQUALIZE

    def __init__(self, model: Path, threads: int = 6, equalize: float = EQUALIZE) -> None:
        # Threads, measured: 4 threads 5.8 s, 6 threads 4.4 s, 12 threads 4.3 s for 57 s of speech.
        options = session_options(threads)
        # Threads that wait must sleep, because a live session can run while the encoder makes a new voice. Measured with
        # `clear` and 20 s of this work, two runs each: 1 and 2 breaks in the live sound with spinning, 0 and 0 without.
        # The longest block went from 63 ms to 50 ms, and the encoder was as fast.
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self._session = ort.InferenceSession(str(model), options, providers=["CPUExecutionProvider"])
        self.equalize_amount = equalize

    def embed(self, samples: np.ndarray) -> np.ndarray:
        return self._session.run(None, {"wav": samples[None].astype(np.float32, copy=False)})[0][0]

    def quick(self, samples: np.ndarray) -> Voice | None:
        """A first profile from 8 seconds of the speech in `samples`. None when there is less than 1 second of speech.

        The profile is less accurate than the profile of `enroll` (see QUICK_HEAD_SECONDS), and it is ready in 0.5 seconds."""
        segments = speech_segments(samples)
        speech = sum(map(len, segments))
        if speech < SAMPLE_RATE:
            return None
        pieces = [segment[: int(_QUICK_SECONDS * SAMPLE_RATE)] for segment in equalize(segments, self.equalize_amount)[:_QUICK_PIECES]]
        embedding = np.mean([self.embed(piece) for piece in pieces], axis=0)
        return Voice(embedding.astype(np.float32), sum(map(len, pieces)) / SAMPLE_RATE, len(pieces), 1.0, speech / SAMPLE_RATE)

    def keep_main_person(self, segments: list[np.ndarray], vectors: list[np.ndarray], on_step: Callable[[], None] | None = None,
                         like: np.ndarray | None = None) -> tuple[list[np.ndarray], list[np.ndarray]] | None:
        """The segments and vectors of the person who speaks the most in the `segments` of one clip.

        None when the clip has the speech of one person. `vectors` are the vectors of `segments`. `on_step` is called
        after each vector that the encoder makes. With `like`, the result is the person whose vector is nearest to `like`."""
        if len(vectors) < 2 or _cosine_to(np.stack(vectors), np.median(vectors, axis=0)).min() >= _EXAMINE_BELOW:
            return None
        size = int(_WINDOW_SECONDS * SAMPLE_RATE)
        windows = [segment[start : start + size] for segment in segments for start in range(0, len(segment) - size // 2, size)]
        if len(windows) < 4:
            return None
        window_vectors = []
        for window in equalize(windows, self.equalize_amount):
            window_vectors.append(self.embed(window))
            if on_step:
                on_step()
        mine = _main_group(np.stack(window_vectors), like)
        if mine.all():
            return None
        kept = speech_segments(np.concatenate([window for window, keep in zip(windows, mine) if keep]))
        if not kept:
            return None
        kept_vectors = []
        for segment in equalize(kept, self.equalize_amount):
            kept_vectors.append(self.embed(segment))
            if on_step:
                on_step()
        return kept, kept_vectors

    def main_person(self, clip: np.ndarray, like: np.ndarray | None = None) -> np.ndarray:
        """The speech in `clip` of the person who speaks the most, or of the person with a vector near `like`.

        A clip with one person comes back as it is."""
        segments = speech_segments(clip)
        if sum(map(len, segments)) < SAMPLE_RATE:
            return clip
        vectors = [self.embed(segment) for segment in equalize(segments, self.equalize_amount)]
        kept = self.keep_main_person(segments, vectors, like=like)
        return clip if kept is None else np.concatenate(kept[0])

    def enroll(self, clips: np.ndarray | Iterable[np.ndarray], segments_per_clip: int | None = None,
               on_segment: Callable[[np.ndarray], None] | None = None,
               on_interim: Callable[[Voice], None] | None = None, on_step: Callable[[], None] | None = None) -> Voice:
        """Make a voice profile from 16 kHz samples of the target speaker: one clip, or many clips.

        `on_segment` gets each segment of the profile, when its clip is complete. `on_interim` gets the profile of
        the segments up to that moment, when there are 3, 8, 20 and 50 of them. `on_step` is called after each
        vector that the encoder makes. If a clip has the speech of two persons, the profile gets the person of
        the clips before it that have one person. Without such clips, it gets the person who speaks the most
        (see `keep_main_person`).

        `segments_per_clip` limits the segments that the encoder gets from each clip. The
        segments are then spread across the clip. Each clip is released after its segments
        have their vectors, so many hours of audio do not fill the memory.
        """
        if isinstance(clips, np.ndarray):
            clips = [clips]
        vectors, lengths, found, other, alone = [], [], 0, 0, []
        for clip in clips:
            segments = speech_segments(clip)
            speech = sum(map(len, segments))
            if speech < SAMPLE_RATE:
                continue  # less than 1 second of speech: too short for a reliable vector
            found += speech
            segments = spread(segments, segments_per_clip)
            before = len(vectors)
            for segment, equalized in zip(segments, equalize(segments, self.equalize_amount)):
                vectors.append(self.embed(equalized))
                lengths.append(len(segment))
                if on_step:
                    on_step()
                if on_interim and len(vectors) in _INTERIM_AT:
                    on_interim(_profile(vectors, lengths, found))
            kept = self.keep_main_person(segments, vectors[before:], on_step, np.mean(alone, axis=0) if alone else None)
            if kept is None:
                alone += vectors[before:]
            else:
                other += sum(map(len, segments)) - sum(map(len, kept[0]))
                segments = kept[0]
                vectors[before:], lengths[before:] = kept[1], [len(segment) for segment in segments]
            if on_segment:
                for segment in segments:
                    on_segment(segment)
        if not vectors:
            raise ValueError("The audio has less than 1 second of speech.")
        return _profile(vectors, lengths, found, other)


def _two_groups(vectors: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Divide `vectors` into two groups by their directions. Gives the group of each vector (0 or 1) and the two mean directions."""
    unit = vectors / (np.linalg.norm(vectors, axis=1, keepdims=True) + 1e-12)
    first, second = np.unravel_index(np.argmin(unit @ unit.T), (len(unit), len(unit)))
    centers = unit[[first, second]]
    groups = np.argmax(unit @ centers.T, axis=1)
    for _ in range(20):
        if len(set(groups.tolist())) < 2:
            break
        centers = np.stack([unit[groups == group].mean(axis=0) for group in (0, 1)])
        centers /= np.linalg.norm(centers, axis=1, keepdims=True) + 1e-12
        new = np.argmax(unit @ centers.T, axis=1)
        if (new == groups).all():
            break
        groups = new
    return groups, centers


def _main_group(vectors: np.ndarray, like: np.ndarray | None = None) -> np.ndarray:
    """True for each of `vectors` that is from the person with the most vectors, or from the person near `like`.

    All True when one person made the vectors."""
    active = np.arange(len(vectors))
    for _ in range(3):
        if len(active) < 4:
            break
        groups, centers = _two_groups(vectors[active])
        if centers[0] @ centers[1] >= _SAME_PERSON_COSINE:
            break
        counts = np.bincount(groups, minlength=2)
        mine = int(np.argmax(counts if like is None else centers @ like))
        active = active[groups == mine]
        if counts.min() >= _LEAST_OTHER_SHARE * len(vectors):
            return np.isin(np.arange(len(vectors)), active)  # the other group was a second person
        if groups.tolist().count(mine) == counts.min():
            break  # `like` is in the small group
        # The small group is noise, not a person. The search continues in the other vectors.
    return np.ones(len(vectors), bool)


def _profile(vectors: list[np.ndarray], lengths: list[int], found: int, other: int = 0) -> Voice:
    """The profile of the segments with these vectors and lengths. `found` is all the speech in the audio, in samples,
    and `other` is the speech of a second person that is not in the segments."""
    vectors, lengths = np.stack(vectors), np.array(lengths)
    keep = np.ones(len(vectors), bool)
    if len(vectors) >= 3:
        keep = _cosine_to(vectors, np.median(vectors, axis=0)) >= _OUTLIER_COSINE
        if not keep.any():
            keep[:] = True
    embedding = vectors[keep].mean(axis=0)
    return Voice(
        embedding=embedding.astype(np.float32),
        seconds_used=float(lengths[keep].sum()) / SAMPLE_RATE,
        segments=int(keep.sum()),
        consistency=float(_cosine_to(vectors[keep], embedding).mean()),
        seconds_found=found / SAMPLE_RATE,
        seconds_other=other / SAMPLE_RATE,
    )


class SegmentSample:
    """Keeps at most `most` of the segments that `add` gets, at equal distances across all of them."""

    def __init__(self, most: int = 24) -> None:
        self.segments: list[np.ndarray] = []
        self._most, self._step, self._seen = most, 1, 0

    def add(self, segment: np.ndarray) -> None:
        if self._seen % self._step == 0:
            self.segments.append(segment)
            if len(self.segments) > self._most:
                self.segments, self._step = self.segments[::2], self._step * 2
        self._seen += 1


def spread(items: list, most: int | None) -> list:
    """At most `most` of `items`, at equal distances from the first to the last."""
    if most is None or len(items) <= most:
        return items
    if most == 1:
        return [items[len(items) // 2]]
    return [items[round(i * (len(items) - 1) / (most - 1))] for i in range(most)]


def _cosine_to(vectors: np.ndarray, reference: np.ndarray) -> np.ndarray:
    return vectors @ reference / (np.linalg.norm(vectors, axis=1) * np.linalg.norm(reference) + 1e-12)
