"""Removes the echo of the room from the microphone sound.

The speech encoder is trained on speech from a near microphone. A test with the model of a room
(4 m by 5 m, decay time 0.4 s) gave these word errors with `clear` and 444 words: 5.0% with the
microphone 10 cm from the mouth, 11.7% at 50 cm and 22.1% at 1 m.

The filter is the weighted prediction error method (WPE) in its recursive form, for one microphone.
For each frequency band, it estimates the late echo in a frame from the frames 32 ms to 104 ms
before, and subtracts it. It learns the room while the person speaks. With the filter in the
engine, the same test gave 9.0% at 50 cm and 16.0% at 1 m, from the start of each stream. At 10 cm
it gave 6.3%, so the filter is an option for a far microphone, and it is off by default.
"""
from __future__ import annotations

import numpy as np

SIZE, HOP = 512, 128  # samples of 16 kHz in a frame, and between frames
DELAY = SIZE - HOP  # samples: the output is this much later than the input
_TAPS = 10  # frames that estimate the echo
_GAP = 3  # frames between them and the frame that they estimate: the speech itself stays
_MEMORY = 0.9999  # the weight of the past for each new frame (a memory of 80 s)
_WINDOW = np.sqrt(np.hanning(SIZE + 1)[:SIZE])
_BINS = SIZE // 2 + 1


class EchoFilter:
    """A stream filter. The output has the length of the input, in multiples of `HOP`: the rest waits."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        """Forget the room and the audio received so far."""
        self._inverse = np.tile(np.eye(_TAPS, dtype=np.complex128), (_BINS, 1, 1))
        self._taps = np.zeros((_BINS, _TAPS), np.complex128)
        self._past = np.zeros((_TAPS + _GAP, _BINS), np.complex128)  # the newest frame is the last one
        self._input = np.zeros(SIZE - HOP)  # the samples before the next hop
        self._waiting = np.zeros(0)  # samples that do not fill a hop
        self._overlap = np.zeros(SIZE)

    def process(self, samples: np.ndarray) -> np.ndarray:
        samples = np.concatenate((self._waiting, samples)) if len(self._waiting) else np.asarray(samples, np.float64)
        count = len(samples) // HOP
        self._waiting = samples[count * HOP :].copy()
        out = np.empty(count * HOP, np.float32)
        for number in range(count):
            frame = np.concatenate((self._input, samples[number * HOP : (number + 1) * HOP]))
            self._input = frame[HOP:]
            self._overlap += np.fft.irfft(self._step(np.fft.rfft(frame * _WINDOW)), SIZE) * _WINDOW
            out[number * HOP : (number + 1) * HOP] = self._overlap[:HOP] * (2 * HOP / SIZE)
            self._overlap = np.concatenate((self._overlap[HOP:], np.zeros(HOP)))
        return out

    def _step(self, frame: np.ndarray) -> np.ndarray:
        window = self._past[:_TAPS][::-1].T  # for each band, the frames that estimate the echo
        clean = frame - np.einsum("fi,fi->f", np.conj(self._taps), window)
        # A lower limit for this power that follows the level of the band was worse: 13.3% in the place
        # of 6.3% for a near microphone.
        power = np.maximum((np.abs(frame) ** 2 + (np.abs(self._past[-_GAP:]) ** 2).sum(axis=0)) / (_GAP + 1), 1e-10)
        top = np.einsum("fij,fj->fi", self._inverse, window)
        gain = top / (_MEMORY * power + np.einsum("fi,fi->f", np.conj(window), top).real)[:, None]
        inverse = (self._inverse - np.einsum("fi,fj->fij", gain, np.einsum("fj,fjm->fm", np.conj(window), self._inverse))) / _MEMORY
        taps = self._taps + gain * np.conj(clean)[:, None]
        self._past = np.concatenate((self._past[1:], frame[None]))
        # A filter that makes the sound much louder is wrong: start again, and give the sound as it came.
        if not np.isfinite(clean).all() or (np.abs(clean) ** 2).sum() > 4 * (np.abs(frame) ** 2).sum() + 1e-6:
            self._inverse = np.tile(np.eye(_TAPS, dtype=np.complex128), (_BINS, 1, 1))
            self._taps = np.zeros((_BINS, _TAPS), np.complex128)
            return frame
        self._inverse, self._taps = inverse, taps
        return clean
