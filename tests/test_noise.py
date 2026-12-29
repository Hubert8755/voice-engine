from pathlib import Path

import numpy as np
import pytest

from voice_engine.noise import NoiseFilter

MODEL = Path(__file__).parent.parent / "models" / "noise" / "gtcrn_simple.onnx"
pytestmark = pytest.mark.skipif(not MODEL.exists(), reason="the noise filter model is not downloaded")


def _level(samples: np.ndarray) -> float:
    return float(np.sqrt(np.mean(samples**2)))


def test_noise_filter_keeps_the_length_and_removes_steady_noise():
    noise = 0.05 * np.random.default_rng(0).standard_normal(32000).astype(np.float32)
    out = NoiseFilter(MODEL).process(noise)
    assert len(out) == len(noise) and out.dtype == np.float32
    assert _level(out[8000:]) < 0.5 * _level(noise[8000:])


def test_noise_filter_gives_the_same_result_for_the_same_samples():
    noise = 0.05 * np.random.default_rng(1).standard_normal(16000).astype(np.float32)
    one = NoiseFilter(MODEL)
    assert np.array_equal(one.process(noise), one.process(noise))
