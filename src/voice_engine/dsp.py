"""Streaming sample-rate conversion by a whole-number ratio.

The model runs at 16 kHz and Windows audio devices run at 48 kHz. A short
linear-phase filter adds about 1 ms of delay in each direction. A general
resampler library adds more delay and one more dependency.
"""
from __future__ import annotations

import numpy as np

_TAPS_PER_PHASE = 32
_KAISER_BETA = 8.0


def _lowpass(ratio: int) -> np.ndarray:
    """Windowed-sinc low-pass filter with its cutoff below the lower Nyquist frequency."""
    length = _TAPS_PER_PHASE * ratio - 1
    centre = (length - 1) / 2
    n = np.arange(length) - centre
    cutoff = 0.94 / ratio  # fraction of the higher Nyquist frequency
    taps = cutoff * np.sinc(cutoff * n) * np.kaiser(length, _KAISER_BETA)
    return (taps / taps.sum()).astype(np.float32)


class Downsampler:
    """Reduce the sample rate by `ratio`. The filter state continues between calls."""

    def __init__(self, ratio: int) -> None:
        self.ratio = ratio
        self.taps = _lowpass(ratio)
        self.delay_input_samples = (len(self.taps) - 1) // 2
        self._history = np.zeros(len(self.taps) - 1, np.float32)
        self._phase = 0  # input samples to skip before the next output sample

    def process(self, samples: np.ndarray) -> np.ndarray:
        if len(samples) == 0:
            return np.zeros(0, np.float32)
        joined = np.concatenate((self._history, samples.astype(np.float32, copy=False)))
        filtered = np.convolve(joined, self.taps, mode="valid")  # one value for each new sample
        out = filtered[self._phase :: self.ratio]
        self._phase = (self._phase - len(filtered)) % self.ratio
        self._history = joined[len(joined) - (len(self.taps) - 1) :]
        return np.ascontiguousarray(out)


class Upsampler:
    """Increase the sample rate by `ratio`. The filter state continues between calls."""

    def __init__(self, ratio: int) -> None:
        self.ratio = ratio
        self.taps = _lowpass(ratio) * ratio
        self.delay_output_samples = (len(self.taps) - 1) // 2
        self._history = np.zeros(len(self.taps) - 1, np.float32)

    def process(self, samples: np.ndarray) -> np.ndarray:
        if len(samples) == 0:
            return np.zeros(0, np.float32)
        stuffed = np.zeros(len(samples) * self.ratio, np.float32)
        stuffed[:: self.ratio] = samples
        joined = np.concatenate((self._history, stuffed))
        out = np.convolve(joined, self.taps, mode="valid")
        self._history = joined[len(joined) - (len(self.taps) - 1) :]
        return out.astype(np.float32, copy=False)
