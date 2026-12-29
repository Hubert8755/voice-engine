"""Streaming voice conversion: 16 kHz samples in, 16 kHz samples in the target voice out.

The pipeline is MeanVC2 (ASLP-lab, Apache-2.0):

    samples -> filterbank -> speech encoder -> decoder (mean flow) -> vocoder -> samples

The speech encoder removes the voice of the person who speaks and keeps the
words and the rhythm. The decoder draws the same words in the target voice.
All state between calls is in this object, so `process` accepts blocks of any
length.

The stream geometry comes from `meta.json`, which `tools/export_onnx.py`
writes. The host loop follows `runtime/run_rt.py` of MeanVC2 and
`tool/onnx_stream.py` of kiarina/meanvc2_onnx, with these changes:

- one encoder call makes output immediately, so the block that the host waits
  for is the encoder stride (80 ms for the 40 ms variant), not 160 ms;
- the decoder cache is never dropped (the exported decoder uses relative
  positions), so there is no discontinuity each 40 s;
- the decoder has fixed shapes, which makes each call about 15% faster;
- the vocoder gets more past frames, which removes the left-edge error at
  each block joint.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort

from .echo import DELAY as ECHO_DELAY
from .echo import HOP as ECHO_HOP
from .echo import EchoFilter

SAMPLE_RATE = 16000
FRAME_SHIFT = 160  # samples between filterbank frames, and samples for each mel frame
FRAME_LENGTH = 400
MEL_BINS = 80
UPSAMPLE = 4  # encoder frames are 40 ms, decoder frames are 10 ms
# The vocoder holds back one frame of output and joins it to the next block with a fade.
# Measured: a fade of 5 ms or less gives more level change at the joints than 10 ms.
_FADE_IN = np.linspace(0, 1, FRAME_SHIFT + 2, dtype=np.float32)[1:-1]
_FADE_OUT = 1 - _FADE_IN
_ALIGN_REACH = 96  # samples (6 ms): how far the new block can move to match the block before
_ALIGN_MINIMUM = 0.5  # below this correlation the sound has no pitch to align
# The content shift (see `Converter.set_voice`) uses the mean content frame of the speech of a person.
_SPEECH_BELOW_PEAK = 10 ** (-30 / 10)  # a frame is speech when its power is above the peak power of the stream minus 30 dB
_SPEECH_FLOOR = 32768.0**2 * 10 ** (-55 / 10)  # and above -55 dB of full scale: the noise of a room with no speech is not speech
_SHIFT_RAMP_FRAMES = 50  # the shift has half of its size after this many speech frames (2 s) of the input
_SHIFT_LIMIT = 5.0  # the largest shift. Measured: the mean frames of two speakers are 3.9 apart (8 speakers, largest 5.0)


def session_options(threads: int = 1) -> ort.SessionOptions:
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    options.add_session_config_entry("session.set_denormal_as_zero", "1")
    return options


_GATE_LEARN = 100  # frames (1 s) at the start of a stream in which the gate stays open and measures the noise
_GATE_NOISE_RISE = 10 ** (0.02 / 10)  # the noise estimate goes up by 2 dB each second, and goes down immediately
_GATE_ABOVE_NOISE = 10 ** (12 / 10)  # speech is 12 dB or more above the noise estimate
_GATE_BELOW_PEAK = 10 ** (-38 / 10)  # and speech is not more than 38 dB below the speech level (see `_LEVEL_RISE`)
_GATE_SILENCE = 1e-9  # a frame power below this (-90 dB) is no sound
_GATE_AHEAD = 4  # frames: the gate opens 40 ms before the speech, which the delay of the models permits
_GATE_HOLD = 25  # frames: the gate stays open for 250 ms after the speech
_GATE_CLOSED = 10 ** (-30 / 20)  # the gain of the output when the gate is closed
_GATE_FALL = 10 ** (-3 / 20)  # the gain goes down by 3 dB each frame, and goes up in 2 frames
_LEVEL_TARGET = 0.012  # the peak of the frame power of speech with a sample peak of 0.3 (mean of 32 utterances)
_LEVEL_MOST = 30.0  # the largest gain for a quiet microphone (30 dB)
# The speech level is the peak of the frame power of the sound above the noise. A short loud sound (a
# bump on the microphone) must not move it far: with a plain peak, one bump closed the gate on quiet
# speech (quality 4.89 -> 3.42 on the NISQA scale, 18 utterances).
_LEVEL_AFTER = 30  # frames of sound (0.3 s) in which the level is the plain peak, and the input gain does not change
_LEVEL_LEARN = 300  # frames of sound (3 s) in which the level goes down quickly, to find the level of the microphone
_LEVEL_LEARN_FALL = 10 ** (-0.2 / 10)  # 20 dB for each second of sound
_LEVEL_FALL = 10 ** (-0.01 / 10)  # after that, the level goes down by 1 dB for each second of sound
_LEVEL_RISE = 10 ** (1 / 10)  # and up by 1 dB for each frame: a bump of 50 ms moves it by 7 dB or less
_LEVEL_UP = 10 ** (0.2 / 20)  # the input gain goes up by 20 dB each second, and goes down with the level
_FRAME_RAMP = np.arange(1, FRAME_SHIFT + 1, dtype=np.float32) / FRAME_SHIFT


class _Gate:
    """Makes the output quiet while the person at the microphone does not speak.

    The models make sound from all that they get. Measured with room noise 35 dB below the speech: the
    output in a speech pause was 21 dB below the converted speech with `clear` and 11 dB with `fast`,
    with bursts at 9 dB below. A listener hears this as a robot sound between the words.

    The gate measures the power of each 10 ms of the microphone. A frame is speech when it is above the
    noise estimate and near the speech peak (see the constants). The output is later than the microphone,
    so the gate knows the frames that come next and opens before the speech.

    The gate also makes a quiet microphone louder for the models. The speech encoder is less accurate
    with quiet speech. Measured with `clear` and 444 words, as the word errors for the sample peak of
    the input: 4.7% for 0.9, 5.0% for 0.3, 5.4% for 0.1, 6.8% for 0.03, 7.7% for 0.01 and 38% for
    0.003. The gain moves the speech peak to that of a sample peak of 0.3, and is never below 1."""

    def __init__(self) -> None:
        self.reset()

    def reset(self, level: float = 0.0) -> None:
        """`level`: the speech level of the same microphone in an earlier stream, or 0.0. With it, the input
        gain is there from the first word. Without it, the gain starts after 0.3 s of sound and then moves by
        20 dB each second. A level that is not correct for this stream moves to the correct one in 0.2 to 1 s."""
        self._frame = np.zeros(FRAME_SHIFT, np.float32)  # the frame of the microphone that is not complete
        self._filled = 0
        self._loud, self._found = 0.0, 0  # the speech level, and the frames of sound that gave it
        self._boost, self._boost_next = 1.0, 1.0  # the input gain at the start and at the end of the frame
        if level > 0.0:
            self._loud, self._found = level, _LEVEL_AFTER
            self._boost = self._boost_next = _level_gain(level)
        self._recent = [0.0, 0.0]  # the power of the two frames before
        self._noise = np.inf
        self._speech: list[bool] = []  # for each frame of the microphone from `_first`
        self._first = 0
        self._heard = 0  # frames of the microphone
        self._made = 0  # frames of the output
        self._last_speech = -(10**9)
        self._gain = 1.0

    def hear(self, samples: np.ndarray, boost: bool = False) -> np.ndarray:
        """Give the microphone samples before the converter gets them. With `boost`, the result has the input gain."""
        out = np.empty(len(samples), np.float32)
        start = 0
        while start < len(samples):
            count = min(FRAME_SHIFT - self._filled, len(samples) - start)
            piece = samples[start : start + count]
            self._frame[self._filled : self._filled + count] = piece
            ramp = _FRAME_RAMP[self._filled : self._filled + count]
            if self._boost_next > 1.0 or self._boost > 1.0:
                # A loud sound that comes suddenly gets the old gain for 10 to 30 ms. The limits keep it in the range.
                np.clip(piece * (self._boost + (self._boost_next - self._boost) * ramp), -1.0, 1.0, out=out[start : start + count])
            else:
                out[start : start + count] = piece
            self._filled += count
            start += count
            if self._filled == FRAME_SHIFT:
                self._filled = 0
                self._frame_end(float(np.square(self._frame).mean()))
        return out if boost else samples

    def _frame_end(self, power: float) -> None:
        level = (self._recent[0] + self._recent[1] + power) / 3  # one frame of noise moves too much
        self._recent = [self._recent[1], power]
        self._noise = max(level, 1e-12) if level < self._noise else self._noise * _GATE_NOISE_RISE
        limit = max(self._noise * _GATE_ABOVE_NOISE, _GATE_SILENCE)
        if level > limit:
            if self._found < _LEVEL_AFTER:
                self._loud = max(self._loud, level)
            elif level > self._loud:
                self._loud = min(level, self._loud * _LEVEL_RISE)
            else:
                self._loud = max(level, self._loud * (_LEVEL_LEARN_FALL if self._found < _LEVEL_LEARN else _LEVEL_FALL))
            self._found += 1
        self._speech.append(self._heard < _GATE_LEARN or level > max(limit, self._loud * _GATE_BELOW_PEAK))
        self._heard += 1
        # The gain of each sample comes from the frames before its frame, so the block size does not change it.
        self._boost = self._boost_next
        if self._found >= _LEVEL_AFTER:
            self._boost_next = min(_level_gain(self._loud), self._boost * _LEVEL_UP)

    @property
    def level(self) -> float:
        """The speech level (the power of 30 ms): that of this stream after 0.3 s of sound, and before that the
        level that `reset` got."""
        return self._loud if self._found >= _LEVEL_AFTER else 0.0

    def apply(self, converted: np.ndarray, enabled: bool) -> np.ndarray:
        """The gain for the converted samples. The converter makes full frames, in the time of the microphone."""
        count = len(converted) // FRAME_SHIFT
        if not count:
            return converted
        gains = np.empty(count + 1, np.float32)
        gains[0] = self._gain
        for number in range(count):
            frame = self._made + number
            # Speech in the frames from `frame - hold` to `frame + ahead` opens the gate.
            oldest = max(self._last_speech + 1, frame - _GATE_HOLD, self._first)
            for known in range(oldest, min(frame + _GATE_AHEAD, self._heard - 1) + 1):
                if self._speech[known - self._first]:
                    self._last_speech = known
            is_open = self._last_speech >= frame - _GATE_HOLD
            self._gain = min(1.0, self._gain + 0.5) if is_open else max(_GATE_CLOSED, self._gain * _GATE_FALL)
            gains[number + 1] = self._gain
        self._made += count
        drop = self._made - _GATE_HOLD - 1 - self._first
        if drop > 1000:  # a long session does not keep all its frames
            del self._speech[:drop]
            self._first += drop
        if not enabled:
            return converted
        ramp = (np.arange(1, FRAME_SHIFT + 1, dtype=np.float32) / FRAME_SHIFT)[None]
        curve = (gains[:-1, None] + (gains[1:] - gains[:-1])[:, None] * ramp).reshape(-1)
        out = converted.copy()
        out[: len(curve)] *= curve
        out[len(curve) :] *= gains[-1]
        return out


def _steady_gain(clip: np.ndarray) -> np.float32:
    """The input gain that `_Gate` gives to the speech in `clip` when it knows the level."""
    frames = clip[: len(clip) // FRAME_SHIFT * FRAME_SHIFT].reshape(-1, FRAME_SHIFT)
    if len(frames) < 3:
        return np.float32(1.0)
    peak = float(np.convolve(np.square(frames).mean(axis=1), np.ones(3) / 3, mode="valid").max())
    return np.float32(_level_gain(peak) if peak else 1.0)


def _level_gain(level: float) -> float:
    """The input gain that moves the speech level `level` to the usual one. It is 1 to `_LEVEL_MOST`."""
    return min(max(1.0, (_LEVEL_TARGET / max(level, 1e-12)) ** 0.5), _LEVEL_MOST)


def shift_between(target: np.ndarray, speaker: np.ndarray, part: float) -> np.ndarray:
    """What to add to the content frames of a person with the mean frame `speaker`, so that they are nearer
    to the frames of a voice with the mean frame `target`. `part` is the part of the difference to use.
    The result is not longer than `part * _SHIFT_LIMIT`."""
    difference = np.asarray(target, np.float64) - speaker
    return (part * min(1.0, _SHIFT_LIMIT / max(float(np.linalg.norm(difference)), 1e-9)) * difference).astype(np.float32)


class Converter:
    """Convert a speech stream to the voice given by `set_voice`."""

    def __init__(
        self,
        model_dir: Path,
        *,
        int8: bool = True,
        steps: int = 2,
        vocoder_context: int = 8,
        threads: int = 1,
        seed: int = 0,
        predict_lookahead: bool = True,
        align_joints: bool = True,
        sharpen: float = 0.6,
        noise: float = 0.7,
        content_shift: float = 1.0,
        mel_match: float = 0.0,
        mel_match_passes: int = 1,
        gate: bool = True,
        auto_level: bool = True,
        echo_filter: bool = False,
    ) -> None:
        """`predict_lookahead` decodes a chunk when it arrives, 40 ms earlier. The decoder gets an
        estimate in the place of the look-ahead frames that it must usually wait for. The estimate
        comes from one more encoder call on the audio that is there for the next frame, with the
        last filterbank frame repeated for the part that is not.

        Measured over the four variants: the similarity to the target changes by -0.007 to +0.003
        and the word errors by -1.0 to +0.9 points, which is the spread of the measurement.
        An estimate that only repeats the last content frame gave 12.0% word errors.
        The 8-bit vocoder is not used: it decreased the sound quality from 3.19 to 2.94.

        `sharpen` makes the fine structure across the mel bins of the decoder output larger
        (see `_sharpen`). Measured with three speaker models, a target session that the
        enrollment did not get, and the fast variant: 0.3 raises the similarity to the target by
        0.007, 0.6 by 0.013, 1.0 by 0.010, and 1.5 by 0.007. With 0.6 the word errors stayed at
        8.1% and the sound quality went from 3.28 to 3.30. The same filter on the mean of 5 bins
        gave 0.006. The low 20 bins give 0.008 of the gain, and bins 20 to 60 give 0.001.
        For 12 other targets, which did not select the value, 0.3 and 0.6 each raise the
        similarity by 0.004 (95% interval 0.001 to 0.006).

        `noise` is the size of the random frames that the decoder starts from. The decoder learned
        with 1.0. A smaller start gives an output nearer to the mean of what the decoder can make
        for the same content. Measured with 0.7 against 1.0 on 510 clips of 132 speakers that did
        not select the value, two speech recognizers: the word errors go from 24.6% to 23.8% (fast),
        25.0% to 23.6% (balanced), 22.6% to 21.9% (rich), and 21.9% to 21.0% (clear). The similarity
        to the target goes up by 0.004 to 0.007 and the sound quality by 0.03 to 0.05; the 95%
        intervals of these two are above 0 for each variant. A start of 0 gave no more than 0.7."""
        if steps < 1 or vocoder_context < 2:
            raise ValueError("steps must be 1 or more, and vocoder_context must be 2 or more.")
        model_dir = Path(model_dir)
        self.meta = json.loads((model_dir / "meta.json").read_text())
        meta = self.meta
        self.bn_window: int = meta["bn_window"]
        self.bn_stride: int = meta["bn_stride"]
        self.chunk: int = meta["chunk_frames"]
        self.lookahead: int = meta["lookahead_frames"]
        self.steps = steps
        self.vocoder_context = vocoder_context
        self.predict_lookahead = predict_lookahead
        self.align_joints = align_joints
        self.sharpen = sharpen
        self.noise = noise
        self.content_shift = content_shift
        self.mel_match = mel_match
        self.mel_match_passes = mel_match_passes
        self.gate = gate
        self.auto_level = auto_level
        self.echo_filter = echo_filter  # remove the echo of the room from the input: see `echo.py`
        self._echo = EchoFilter()
        self._gate = _Gate()
        self.hop_samples = self.bn_stride * FRAME_SHIFT
        self._need = self.chunk if predict_lookahead else self.chunk + self.lookahead
        self._latency, self.jitter_samples = self._timing()

        options = session_options(threads)
        suffix = ".int8" if int8 else ""
        files = {"fbank": "fbank", "asr": f"asr{suffix}", "gtm": "gtm", "dit": f"dit{suffix}",
                 "vocos": "vocos"}
        self._session = {
            name: ort.InferenceSession(str(model_dir / f"{file}.onnx"), options, providers=["CPUExecutionProvider"])
            for name, file in files.items()
        }
        if isinstance(self._session["asr"].get_inputs()[3].shape[2], int):
            raise RuntimeError(f"The speech encoder in {model_dir} has a cache of a fixed length. Make the models again with tools/export_onnx.py.")
        self._options = options
        # The decoder and the timbre model in use: (their folder, or None for the standard ones; decoder; timbre model).
        self._decoder: tuple[Path | None, ort.InferenceSession, ort.InferenceSession] = (None, self._session["dit"], self._session["gtm"])
        self._frame_index = np.arange(FRAME_LENGTH)[None, :]
        self._kv_names = [f"{kind}_cache{i}" for i in range(meta["dit_depth"]) for kind in ("k", "v")]
        self._cache_frames: list[int] = meta["dit_cache_frames"]
        self._required_cache: int = meta["required_cache"]  # the speech encoder keeps this number of its past frames (40 ms each)
        edges = [1.0 - i / steps for i in range(steps)] + [0.0]
        self._times = [(np.array([t], np.float32), np.array([r], np.float32)) for t, r in zip(edges, edges[1:])]
        self._seed = seed
        self._voice: dict[str, np.ndarray] | None = None
        self._content_target: np.ndarray | None = None
        # What the converter knows about the person who speaks before the stream starts:
        # (sum of the speech content frames, their number, the peak power).
        self._known_sum, self._known, self._known_peak = np.zeros(256), 0, 0.0
        self._known_is_complete = False
        self._input_level = 0.0
        self.seconds = {"fbank": 0.0, "asr": 0.0, "dit": 0.0, "vocos": 0.0}
        self.reset()

    @property
    def content_key(self) -> str:
        """The name of the speech encoder configuration. A content mean is valid only for its configuration."""
        # The length of the memory is a part of the name: 3.2 s in the place of 0.32 s moves the mean of a voice by 3 to 5,
        # and the means of two voices are 5.4 apart.
        return f"{self.bn_window}x{self.bn_stride}x{self._required_cache}"

    def set_voice(self, embedding: np.ndarray, strength: float = 1.0, content_mean: np.ndarray | None = None,
                  memory_strength: float = 1.0, content_weight: float = 1.0, decoder: Path | None = None) -> None:
        """Select the target voice. `embedding` is the 256-value vector from `enroll`.

        `decoder` is a folder with `dit.int8.onnx` and `gtm.onnx` that `tools/train_voice.py` made for this
        voice. Without it, the voice gets the standard decoder.

        `content_mean` is the result of `content_mean` for speech of the target. With it, each
        content frame moves by the difference between the mean frame of the target and the mean
        frame of the person who speaks. The content frames keep a part of the voice of that
        person (the mean frame of an utterance finds the speaker for 81 of 112 utterances of 8
        speakers), and the decoder learned with content frames of the target's own speech.
        Measured with three speaker models and 4 targets: 0.696 to 0.702 when the speaker is
        known from 60 seconds of speech, 0.705 with all the speech of the two speakers. A scale
        of 1.3 gave 0.700. For 12 other targets the shift adds 0.005 (95% interval 0.001 to
        0.008), and the shift with the sharper output adds 0.009 (0.005 to 0.012). The means need minutes of speech (error 3.5 after 10 seconds, 1.0
        after 60 seconds, 4.7 between speakers).

        `content_weight` is the part of the shift that the converter uses. A mean from little speech
        of the target is not accurate. Measured with `clear`, 4 targets and 32 conversions, as the
        change of the voice match and of the word errors against no shift: -0.001 and +0.8 points
        with a mean from 10 seconds, 0.000 and +1.1 from 20 seconds, +0.004 and +0.3 from 60 seconds,
        +0.004 and +0.5 from 300 seconds. The shift is also not larger than `_SHIFT_LIMIT`. A mean
        that is far from all speakers is not that of a voice. For one messenger clip of 20 seconds,
        the mean was 7.2 from the centre of 8 speakers, who are 2.0 to 3.2 from it. The full shift
        decreased the quality estimate (NISQA) from 4.55 to 4.28, and increased the word errors
        from 4.8% to 7.7%.

        `strength` makes the vector longer for the decoder. Measured: 1.3 raises the similarity
        to the target by 0.016 to 0.017 in each of the four variants, and the word errors by 0.3
        points on average. With the timbre slots at length 1.0 (see below), 1.45 adds 0.004
        (95% interval 0.003 to 0.006) to that for 27 other targets (0.004 for the 15 of them
        that did not select the value), and 0.001 for the 4 targets of the first selection. The word errors and the quality
        estimate did not change (8 targets). 1.4 gave less (+0.004 and +0.002 for two sets of
        targets), and 1.6 gave +0.000 and +0.005.

        `memory_strength` makes the vector longer for the model that makes the 32 timbre slots
        of the decoder. That model is best with the length that it learned with. Measured with
        a strength of 1.3, three speaker models and 8 targets: slots from the vector at length
        1.0 raise the similarity by 0.007 (95% interval 0.004 to 0.010) against slots from the
        vector at length 1.3. A length of 0.78 gave -0.003. For 4 other targets, 1.0 gave
        +0.004 and 1.6 gave -0.021."""
        embedding = np.asarray(embedding, np.float32).reshape(1, 256)
        spks = embedding * np.float32(strength)
        if decoder != self._decoder[0]:
            if decoder is None:
                chosen = (None, self._session["dit"], self._session["gtm"])
            else:
                chosen = (decoder, *(ort.InferenceSession(str(decoder / name), self._options, providers=["CPUExecutionProvider"])
                                     for name in ("dit.int8.onnx", "gtm.onnx")))
        else:
            chosen = self._decoder
        k_mem, v_mem = chosen[2].run(None, {"spks": embedding * np.float32(memory_strength)})
        # A stream that runs in a different thread gets the two values one after the other. The attention
        # cache of the decoder has the same shape for all decoders, so the stream continues.
        self._decoder, self._voice = chosen, {"spks": spks, "k_mem": k_mem, "v_mem": v_mem}
        self._content_target = None if content_mean is None else np.asarray(content_mean, np.float64).reshape(256)
        self._content_weight = float(content_weight)

    def content_mean(self, clips: list[np.ndarray]) -> np.ndarray:
        """The mean content frame of the speech in `clips` (16 kHz samples), for `set_voice`."""
        total, count = self._measure(clips)[:2]
        if not count:
            raise ValueError("The audio has no speech.")
        return (total / count).astype(np.float32)

    def content_frames(self, clip: np.ndarray) -> np.ndarray:
        """The content frames of `clip` (16 kHz samples) at the decoder frame rate, with no content shift:
        what the decoder gets for this speech. For `tools/train_voice.py`. Resets the stream."""
        predict, self.predict_lookahead = self.predict_lookahead, False
        target, self._content_target = self._content_target, None
        try:
            gain = _steady_gain(clip) if self.auto_level else 1.0
            if gain > 1.0:
                clip = np.clip(clip * gain, -1.0, 1.0)  # the level that the stream has
            self.reset()
            for i in range(0, len(clip), self.hop_samples):
                self._encode(clip[i : i + self.hop_samples])
            return self._bn.copy()
        finally:
            self.predict_lookahead, self._content_target = predict, target
            self.reset()

    def learn_speaker(self, samples: np.ndarray, complete: bool = False) -> None:
        """Measure the mean content frame of the person who speaks, before the stream starts.

        Without this call, the converter measures it from the stream, and the content shift
        grows during the first seconds of speech. The result stays after `reset`.
        `complete`: the stream is these samples and no others, so the converter does not
        measure the stream again."""
        samples = np.asarray(samples, np.float32)
        if self.echo_filter:  # the stream of this person gets the filter, so the measurement gets it too
            samples = EchoFilter().process(np.concatenate((samples, np.zeros(ECHO_DELAY + ECHO_HOP, np.float32))))[ECHO_DELAY:]
        self.speaker = self._measure([samples])
        self._known_is_complete = complete

    @property
    def speaker(self) -> tuple[np.ndarray, int, float]:
        """What the converter knows about the person who speaks, from before the stream and from the stream."""
        return self._known_sum + self._heard_sum, self._known + self._heard, self._peak

    @speaker.setter
    def speaker(self, state: tuple[np.ndarray, int, float]) -> None:
        """Give the `speaker` value of an earlier stream of the same person. It stays after `reset`."""
        total, count, peak = state
        self._known_sum, self._known, self._known_peak = np.asarray(total, np.float64).reshape(256), int(count), float(peak)
        self._known_is_complete = False
        self._heard_sum, self._heard, self._peak = np.zeros(256), 0, self._known_peak

    @property
    def speech_level(self) -> float:
        """The speech level at the microphone, before the input gain: that of this stream after 0.3 s of sound,
        and `input_level` before that."""
        return self._gate.level

    @property
    def input_level(self) -> float:
        """The `speech_level` of an earlier stream from the same microphone, or 0.0 when it is not known."""
        return self._input_level

    @input_level.setter
    def input_level(self, level: float) -> None:
        """Set it before the stream starts. The automatic input level then has its gain from the first word.
        The value stays after `reset`."""
        self._input_level = float(level)
        self._gate.reset(self._input_level if self.auto_level else 0.0)

    def _measure(self, clips: list[np.ndarray]) -> tuple[np.ndarray, int, float]:
        """(sum of the speech content frames, their number, the peak power) for `clips`. Resets the stream."""
        predict, self.predict_lookahead = self.predict_lookahead, False
        self._known_is_complete = False
        total, count, peak = np.zeros(256), 0, 0.0
        try:
            for clip in clips:
                gain = _steady_gain(clip) if self.auto_level else 1.0
                if gain > 1.0:
                    clip = np.clip(clip * gain, -1.0, 1.0)  # the level that the stream has
                self.reset()
                self._peak = 0.0
                for i in range(0, len(clip), self.hop_samples):
                    self._encode(clip[i : i + self.hop_samples])
                    self._bn = self._bn[:0]
                total, count, peak = total + self._heard_sum, count + self._heard, max(peak, self._peak)
        finally:
            self.predict_lookahead = predict
            self.reset()
        return total, count, peak

    @property
    def latency_samples(self) -> int:
        """The smallest distance between the input received and the output returned."""
        return self._latency + (ECHO_DELAY if self.echo_filter else 0)

    def reset(self) -> None:
        """Forget the audio received so far. The voice stays selected."""
        meta = self.meta
        self._echo.reset()
        self._gate.reset(self._input_level if self.auto_level else 0.0)
        self._rng = np.random.default_rng(self._seed)  # the same input gives the same output after a reset
        self._samples = np.zeros(0, np.float32)
        self._frames = np.zeros((0, MEL_BINS), np.float32)
        self._power = np.zeros(0, np.float32)  # of each filterbank frame in `_frames`
        self._heard_sum, self._heard, self._peak = np.zeros(256), 0, self._known_peak  # speech content frames of this stream
        self._asr_offset = meta["asr_offset_init"]
        self._att_cache = np.zeros((6, 4, 0, 128), np.float32)  # starts empty and grows to `_required_cache` frames
        self._cnn_cache = np.zeros((6, 1, 256, 8), np.float32)
        self._last_bn: np.ndarray | None = None
        self._future: np.ndarray | None = None  # estimate of the content frames that come next
        self._bn = np.zeros((0, 256), np.float32)
        # The decoder caches have their full length from the start. The bias is minus infinity
        # for the slots that hold no frames yet, so the decoder does not attend to them.
        self._kv = [np.zeros((1, meta["dit_heads"], n, meta["dit_head_dim"]), np.float32) for n in self._cache_frames]
        self._cache_bias = np.full((1, 1, 1, max(self._cache_frames)), -np.inf, np.float32)
        self._cached = 0
        self._noise_tail: np.ndarray | None = None
        self._mel_context: np.ndarray | None = None
        self._wav_tail: np.ndarray | None = None

    def warm_up(self, seconds: float = 1.0) -> None:
        """Run the models on noise so that the first real block is not slow."""
        noise = (np.random.default_rng(0).standard_normal(int(seconds * SAMPLE_RATE)) * 0.01).astype(np.float32)
        self.process(noise)
        self.reset()
        self.seconds = dict.fromkeys(self.seconds, 0.0)

    def process(self, samples: np.ndarray) -> np.ndarray:
        """Give new input samples. Return the converted samples that are ready.

        The result does not depend on how the caller divides the input into blocks.
        """
        if self._voice is None:
            raise RuntimeError("Call set_voice before process.")
        samples = np.asarray(samples, np.float32)
        if self.echo_filter:
            samples = self._echo.process(samples)
        samples = self._gate.hear(samples, self.auto_level)
        out = [self._process_hop(samples[i : i + self.hop_samples]) for i in range(0, len(samples), self.hop_samples)]
        converted = np.concatenate(out) if out else np.zeros(0, np.float32)
        return self._gate.apply(converted, self.gate)

    def _timing(self) -> tuple[int, int]:
        """(latency, jitter) in samples, from a count of the frames that each stage holds.

        The latency is the smallest distance between the input received and the output returned.
        The jitter is how much later than that some output comes, apart from the wait for a block.
        """
        step, pending, frames, queue, consumed, emitted, first, gaps = 80, 0, 0, 0, 0, 0, True, []
        for _ in range(4000):
            pending, consumed = pending + step, consumed + step
            if pending >= FRAME_LENGTH:
                count = 1 + (pending - FRAME_LENGTH) // FRAME_SHIFT
                pending, frames = pending - FRAME_SHIFT * count, frames + count
            while frames >= self.bn_window:
                frames, queue = frames - self.bn_stride, queue + self.bn_stride
            mel = 0
            while queue >= self._need:
                queue, mel = queue - self.chunk, mel + self.chunk
            if mel:
                emitted += (mel - (1 if first else 0)) * FRAME_SHIFT  # one frame waits for the fade
                first = False
            if emitted:
                gaps.append(consumed - emitted)
        return min(gaps), max(gaps) - min(gaps) - self.hop_samples + step

    def _process_hop(self, samples: np.ndarray) -> np.ndarray:
        """At most one hop of input, thus at most one vocoder call."""
        self._encode(samples)
        full = self.chunk + self.lookahead
        mels = []
        while len(self._bn) >= self._need:
            cond = self._bn[:full]
            if len(cond) < full:  # the look-ahead frames did not arrive yet
                cond = np.concatenate((cond, self._future[: full - len(cond)]))
            mels.append(self._decode(cond))
            self._bn = self._bn[self.chunk :]
        if not mels:
            return np.zeros(0, np.float32)
        return self._vocode(np.concatenate(mels, axis=2))

    def _encode(self, samples: np.ndarray) -> None:
        """Samples to content features at the decoder frame rate, appended to the decoder queue."""
        if self._samples.size:
            samples = np.concatenate((self._samples, samples))
        if len(samples) < FRAME_LENGTH:
            self._samples = samples
            return
        count = 1 + (len(samples) - FRAME_LENGTH) // FRAME_SHIFT
        started = time.perf_counter()
        cut = samples[self._frame_index + FRAME_SHIFT * np.arange(count)[:, None]] * np.float32(32768)
        fbank = self._session["fbank"].run(None, {"frames": cut})[0]
        self.seconds["fbank"] += time.perf_counter() - started
        self._samples = samples[FRAME_SHIFT * count :]
        frames = np.concatenate((self._frames, fbank)) if len(self._frames) else fbank
        power = np.concatenate((self._power, np.square(cut).mean(axis=1)))

        started = time.perf_counter()
        start = 0
        while start + self.bn_window <= len(frames):
            if self._asr_offset >= 4000:  # same wrap as upstream; the caches stay valid
                self._asr_offset = max(self._required_cache, self._asr_offset - 4000)
            bn, self._att_cache, self._cnn_cache = self._session["asr"].run(None, {
                "xs": frames[None, start : start + self.bn_window],
                "offset": np.array(self._asr_offset, np.int64),
                "required_cache_size": self._cache_size(),
                "att_cache": self._att_cache,
                "cnn_cache": self._cnn_cache,
            })
            self._asr_offset += self.meta["asr_offset_step"]
            start += self.bn_stride
            self._hear(bn[0], power[start - self.bn_stride : start])
            self._bn = np.concatenate((self._bn, self._upsample(bn[0] + self._shift())))
        self._frames, self._power = frames[start:], power[start:]
        if self.predict_lookahead and start:
            # The next encoder window, as far as each encoder call leaves it. The caches are not kept.
            known = self._frames[: self.bn_window - self.bn_stride]
            window = np.concatenate((known, np.repeat(known[-1:], self.bn_window - len(known), axis=0)))
            guess = self._session["asr"].run(["bn"], {
                "xs": window[None], "offset": np.array(self._asr_offset, np.int64),
                "required_cache_size": self._cache_size(), "att_cache": self._att_cache, "cnn_cache": self._cnn_cache,
            })[0][0]
            points = np.concatenate((self._last_bn, guess + self._shift()))
            weight = (np.arange(1, UPSAMPLE + 1, dtype=np.float32) / UPSAMPLE)[None, :, None]
            self._future = (points[:-1, None, :] * (1 - weight) + points[1:, None, :] * weight).reshape(-1, guess.shape[1])
        self.seconds["asr"] += time.perf_counter() - started

    def _cache_size(self) -> np.ndarray:
        """The length of the encoder cache after the next call. The encoder keeps the correct frames only when it
        gets this number: the upstream model does not limit the number to the frames that it has."""
        return np.array(min(self._required_cache, self._att_cache.shape[2] + self.meta["bn_per_call"]), np.int64)

    def _hear(self, bn: np.ndarray, power: np.ndarray) -> None:
        """Add the speech frames of `bn` to the mean content frame of the person who speaks."""
        if self._known_is_complete:
            return
        levels = power[: UPSAMPLE * len(bn)].reshape(len(bn), UPSAMPLE).mean(axis=1)
        for frame, level in zip(bn, levels):
            self._peak = max(self._peak, float(level))
            if level > max(self._peak * _SPEECH_BELOW_PEAK, _SPEECH_FLOOR):
                self._heard_sum += frame
                self._heard += 1

    def _shift(self) -> np.ndarray | np.float32:
        """What to add to a content frame: toward the mean frame of the target, from that of the person who speaks."""
        total, count = self._known_sum + self._heard_sum, self._known + self._heard
        if self._content_target is None or not count or not self.content_shift:
            return np.float32(0)
        size = self.content_shift * self._content_weight * count / (count + _SHIFT_RAMP_FRAMES)
        return shift_between(self._content_target, total / count, size)

    def _upsample(self, bn: np.ndarray) -> np.ndarray:
        """Linear interpolation from 40 ms frames to 10 ms frames, continuous across calls."""
        previous = bn[:1] if self._last_bn is None else self._last_bn
        self._last_bn = bn[-1:]
        points = np.concatenate((previous, bn))
        weight = (np.arange(1, UPSAMPLE + 1, dtype=np.float32) / UPSAMPLE)[None, :, None]
        return (points[:-1, None, :] * (1 - weight) + points[1:, None, :] * weight).reshape(-1, bn.shape[1])

    def _decode(self, cond: np.ndarray) -> np.ndarray:
        """Content features for one chunk and its look-ahead to mel frames for the chunk."""
        frames = len(cond)
        x = self._rng.standard_normal((1, frames, MEL_BINS), dtype=np.float32) * np.float32(self.noise)
        if self._noise_tail is not None:
            x[:, : self.lookahead] = self._noise_tail  # the look-ahead frames keep the noise they had
        self._noise_tail = x[:, -self.lookahead :].copy()
        feed = {"cond": cond[None], "cache_bias": self._cache_bias, **self._voice, **dict(zip(self._kv_names, self._kv))}
        started = time.perf_counter()
        dit = self._decoder[1]
        for t, r in self._times:
            feed["x"], feed["t"], feed["r"] = x, t, r
            outputs = dit.run(None, feed)
            x = x - (t - r) * outputs[0]
        self._kv = outputs[1:]
        if self._cached < self._cache_bias.shape[3]:
            self._cached = min(self._cache_bias.shape[3], self._cached + self.chunk)
            self._cache_bias[..., self._cache_bias.shape[3] - self._cached :] = 0
        self.seconds["dit"] += time.perf_counter() - started
        mel = np.ascontiguousarray(x[:, : self.chunk].transpose(0, 2, 1))
        return _sharpen(mel, self.sharpen) if self.sharpen else mel

    def _vocode(self, mel: np.ndarray) -> np.ndarray:
        """New mel frames to samples. The last frame of samples waits for the next call.

        Two vocoder calls do not give the frame that they share with the same phase: the
        correlation of the two versions is near 0, and a fade between them makes a dip of
        1.7 dB at each joint. `align_joints` moves the new block by up to 6 ms to the position
        where it matches the held frame (median correlation 0.86), then fades.
        """
        context = self._mel_context
        joined = mel if context is None else np.concatenate((context, mel), axis=2)
        self._mel_context = joined[:, :, -self.vocoder_context :]
        # The vocoder returns one frame less than it gets. The last frame is given two times,
        # so that the samples of all the real frames are there. Measured: no change in quality.
        # One more copy gives the room to move the block to a later position.
        copies = 2 if self.align_joints else 1
        joined = np.concatenate((joined, np.repeat(joined[:, :, -1:], copies, axis=2)), axis=2)
        started = time.perf_counter()
        wav = self._session["vocos"].run(None, {"mel": (joined + 1) / 2})[0].reshape(-1)
        for _ in range(self.mel_match_passes if self.mel_match else 0):
            wav = _match_mel(wav, joined[0], self.mel_match)
        self.seconds["vocos"] += time.perf_counter() - started
        count = mel.shape[2] * FRAME_SHIFT
        if context is None:
            self._wav_tail = wav[count - FRAME_SHIFT : count].copy()
            return wav[: count - FRAME_SHIFT].astype(np.float32, copy=False)
        start = (context.shape[2] - 1) * FRAME_SHIFT  # the held frame in the new call
        tail, shift, match = self._wav_tail, 0, 1.0
        if self.align_joints:
            shift, match = _best_shift(tail, wav, start)
        wav = wav[start + shift :]
        # The fade keeps the level also when the two versions do not match.
        level = np.sqrt(_FADE_IN**2 + _FADE_OUT**2 + 2 * _FADE_IN * _FADE_OUT * match)
        joint = (tail * _FADE_OUT + wav[:FRAME_SHIFT] * _FADE_IN) / level
        self._wav_tail = wav[count : count + FRAME_SHIFT].copy()
        return np.concatenate((joint, wav[FRAME_SHIFT:count])).astype(np.float32, copy=False)


def _mel_filters() -> np.ndarray:
    """The mel filters of the decoder and the vocoder: [513 frequency bins, 80 mel bins], Slaney scale and area."""
    def to_mel(hz):
        hz = np.asarray(hz, np.float64)
        return np.where(hz >= 1000.0, 15.0 + np.log(np.maximum(hz, 1e-9) / 1000.0) / (np.log(6.4) / 27.0), hz * 3.0 / 200.0)

    def to_hz(mel):
        return np.where(mel >= 15.0, 1000.0 * np.exp((np.log(6.4) / 27.0) * (mel - 15.0)), mel * 200.0 / 3.0)

    edges = to_hz(np.linspace(to_mel(0.0), to_mel(SAMPLE_RATE / 2), MEL_BINS + 2))
    bins = np.linspace(0.0, SAMPLE_RATE / 2, _MATCH_FFT // 2 + 1)
    up = (bins[:, None] - edges[None, :-2]) / (edges[1:-1] - edges[:-2])[None]
    down = (edges[None, 2:] - bins[:, None]) / (edges[2:] - edges[1:-1])[None]
    return (np.maximum(0.0, np.minimum(up, down)) * (2.0 / (edges[2:] - edges[:-2]))[None]).astype(np.float32)


_MATCH_FFT, _MATCH_WINDOW = 1024, 640
_MATCH_LEFT = (_MATCH_FFT - _MATCH_WINDOW) // 2
_MATCH_HANN = (0.5 - 0.5 * np.cos(2 * np.pi * np.arange(_MATCH_WINDOW) / _MATCH_WINDOW)).astype(np.float32)
_MATCH_FILTERS = _mel_filters()
# For each frequency bin, the share of each mel bin that the frequency bin goes to.
_MATCH_BACK = _MATCH_FILTERS / np.maximum(_MATCH_FILTERS.sum(1, keepdims=True), 1e-8)
_MATCH_FLOOR = np.float32(10 ** (-95 / 20))  # the lowest level that a mel value can show
_MATCH_LIMIT = 4.0  # the largest change of one mel bin (12 dB)


def _match_mel(wav: np.ndarray, mel: np.ndarray, amount: float) -> np.ndarray:
    """Change the magnitudes of the vocoder output `wav` so that its mel spectrum is `mel` ([bins, frames], -1 to 1).

    The vocoder does not give exactly the spectrum that it gets. The phases stay, so the sound has no new joints.
    `amount` 1.0 is the full change of each mel bin, and 0.5 is half of it in dB."""
    frames = len(wav) // FRAME_SHIFT + 1
    half = _MATCH_WINDOW // 2
    padded = np.concatenate((np.zeros(half, np.float32), wav, np.zeros(half, np.float32)))
    index = np.arange(frames)[:, None] * FRAME_SHIFT + np.arange(_MATCH_WINDOW)[None]
    buffer = np.zeros((frames, _MATCH_FFT), np.float32)
    buffer[:, _MATCH_LEFT : _MATCH_LEFT + _MATCH_WINDOW] = padded[index] * _MATCH_HANN
    spectrum = np.fft.rfft(buffer, axis=1)
    have = np.abs(spectrum) @ _MATCH_FILTERS
    want = 10.0 ** ((57.5 * (mel.T[:frames] + 1.0) - 95.0) / 20.0)
    ratio = np.clip((want + _MATCH_FLOOR) / (have + _MATCH_FLOOR), 1 / _MATCH_LIMIT, _MATCH_LIMIT) ** amount
    gain = ratio @ _MATCH_BACK.T
    gain[:, _MATCH_FILTERS.sum(1) < 1e-8] = 1.0
    pieces = np.fft.irfft(spectrum * gain, n=_MATCH_FFT, axis=1)[:, _MATCH_LEFT : _MATCH_LEFT + _MATCH_WINDOW] * _MATCH_HANN
    out = np.zeros(len(padded), np.float64)
    weight = np.zeros(len(padded), np.float64)
    np.add.at(out, index, pieces)
    np.add.at(weight, index, np.broadcast_to(_MATCH_HANN**2, pieces.shape))
    return (out[half:-half] / np.maximum(weight[half:-half], 1e-8)).astype(np.float32)


def _sharpen(mel: np.ndarray, amount: float) -> np.ndarray:
    """Add `amount` times the difference between each mel bin and the mean of it and its two neighbors.

    `mel` is [1, bins, frames]. The decoder output is smoother across the bins than real speech."""
    padded = np.pad(mel, ((0, 0), (1, 1), (0, 0)), mode="edge")
    return mel + np.float32(amount / 3) * (2 * mel - padded[:, :-2] - padded[:, 2:])


def _best_shift(tail: np.ndarray, wav: np.ndarray, start: int) -> tuple[int, float]:
    """(shift in samples, correlation from 0 to 1) at which `wav` from `start + shift` matches `tail`."""
    reach = min(_ALIGN_REACH, start)
    span = wav[start - reach : start + reach + len(tail)]
    energy = np.convolve(span * span, np.ones(len(tail), np.float32), "valid")
    scale = float(np.linalg.norm(tail))
    if scale < 1e-6:
        return 0, 0.0
    score = np.correlate(span, tail, "valid") / (np.sqrt(energy) * scale + 1e-9)
    # A small cost for distance: of two positions that match, the nearer one moves less speech.
    best = int(np.argmax(score - 0.1 * np.abs(np.arange(-reach, reach + 1)) / max(1, reach)))
    if score[best] < _ALIGN_MINIMUM:
        return 0, float(np.clip(score[reach], 0.0, 1.0))
    return best - reach, float(np.clip(score[best], 0.0, 1.0))
