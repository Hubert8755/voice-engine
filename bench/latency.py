"""Measure the delay of the complete live path, with no sound card.

A recorded utterance plays into the live session at real-time speed, and a clock
takes the place of the sound card. The delay is the shift that best aligns the
loudness curve of the output with the loudness curve of the input. A real sound
card adds its own input and output delay to this figure.

Run:  uv run bench/latency.py <speech file> [variant] [steps] [reserve ms] [wait]

`wait` stops the prediction of the look-ahead, as `voice live --wait` does.
"""
import sys
import time
from pathlib import Path

import numpy as np

from voice_engine.cli import MODELS
from voice_engine.dsp import Upsampler
from voice_engine.enroll import load_clip
from voice_engine.live import DEVICE_RATE, NO_DEVICE, LiveSession
from voice_engine.stream import Converter

speech = load_clip(Path(sys.argv[1]))[: 16000 * 30]
variant = sys.argv[2] if len(sys.argv) > 2 else "fast"
steps = int(sys.argv[3]) if len(sys.argv) > 3 else 2
reserve = float(sys.argv[4]) if len(sys.argv) > 4 else 20.0

converter = Converter(MODELS / variant, steps=steps, predict_lookahead="wait" not in sys.argv[5:])
converter.set_voice(np.random.default_rng(0).standard_normal(256).astype(np.float32) * 0.14)
converter.warm_up()
source = Upsampler(3).process(speech)
session = LiveSession(converter, output_device=NO_DEVICE, input_samples=source, record=True, reserve_ms=reserve)
session.start()
while not session.input_finished:
    time.sleep(0.01)
stats = session.stats()  # before the buffer runs empty at the end of the file
time.sleep(0.5)
session.stop()
played = np.concatenate(session.played)


def loudness(samples: np.ndarray) -> np.ndarray:
    """Level in dB for each millisecond."""
    frames = samples[: len(samples) // 48 * 48].reshape(-1, 48)
    return 10 * np.log10((frames**2).mean(axis=1) + 1e-9)


a, b = loudness(source), loudness(played)
n = min(len(a), len(b)) - 600
a, b = a[:n] - a[:n].mean(), b - b.mean()
scores = [float(a @ b[lag : lag + n]) for lag in range(600)]
measured = int(np.argmax(scores))
print(f"variant {variant}, steps {steps}, reserve {stats.reserve_ms:.0f} ms")
print(f"compute for each block: mean {stats.compute_ms_mean:.1f} ms, max {stats.compute_ms_max:.1f} ms")
print(f"dropouts {stats.dropouts}, trims {stats.trims}")
print(f"delay predicted {stats.latency_ms:.0f} ms, measured {measured} ms (sound card not included)")
