"""A noise filter for the recordings of a voice.

GTCRN (Xiaobin Rong and others, MIT license) is a small network that removes noise from speech at
16 kHz. `tools/train_voice.py` uses it before it trains a decoder on a recording, because a decoder
that learns from a recording with noise also learns the noise.

Measured with one voice note (noise 34 dB below the speech) and a decoder trained on it, with 8
conversions: the quality estimate (NISQA) was 3.52 without the filter and 4.38 with it. The voice
match against the filtered note was 0.552 and 0.592.

The enrollment does not use the filter. Measured with 8 voices and 32 conversions for each line:
the voice match was 0.627 without the filter and 0.615 with it for clean recordings, and 0.627 and
0.620 for recordings with noise 33 dB below the speech.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import onnxruntime as ort

from .stream import session_options

_SIZE, _HOP = 512, 256
_WINDOW = np.sqrt(np.hanning(_SIZE + 1)[:_SIZE]).astype(np.float32)


class NoiseFilter:
    def __init__(self, model: Path) -> None:
        if not model.exists():
            raise ValueError(f"{model} is not there. Run tools/fetch_models.py.")
        self._session = ort.InferenceSession(str(model), session_options(1), providers=["CPUExecutionProvider"])

    def process(self, samples: np.ndarray) -> np.ndarray:
        """The 16 kHz `samples` with less noise, at the same length and with no delay."""
        samples = np.asarray(samples, np.float32)
        cache = {entry.name: np.zeros(entry.shape, np.float32) for entry in self._session.get_inputs()[1:]}
        padded = np.concatenate((np.zeros(_HOP, np.float32), samples, np.zeros(_SIZE, np.float32)))
        out = np.zeros(len(padded), np.float32)
        for start in range(0, len(padded) - _SIZE + 1, _HOP):
            spectrum = np.fft.rfft(padded[start : start + _SIZE] * _WINDOW)
            frame = np.stack((spectrum.real, spectrum.imag), axis=-1).astype(np.float32)[None, :, None, :]
            clean, *state = self._session.run(None, {"mix": frame, **cache})
            cache = dict(zip(cache, state))
            out[start : start + _SIZE] += np.fft.irfft(clean[0, :, 0, 0] + 1j * clean[0, :, 0, 1], _SIZE).astype(np.float32) * _WINDOW
        return out[_HOP : _HOP + len(samples)]
