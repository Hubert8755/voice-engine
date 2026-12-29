import numpy as np

from voice_engine.dsp import Downsampler, Upsampler


def _tone(freq, rate, seconds=0.5):
    return np.sin(2 * np.pi * freq * np.arange(int(rate * seconds)) / rate).astype(np.float32)


def _in_blocks(resampler, samples, sizes):
    out, position, i = [], 0, 0
    while position < len(samples):
        size = sizes[i % len(sizes)]
        out.append(resampler.process(samples[position : position + size]))
        position += size
        i += 1
    return np.concatenate(out)


def test_block_size_does_not_change_the_output():
    signal = np.random.default_rng(0).standard_normal(48000).astype(np.float32)
    assert np.allclose(Downsampler(3).process(signal), _in_blocks(Downsampler(3), signal, [1, 7, 480, 479, 1024]), atol=1e-6)
    low = signal[:16000]
    assert np.allclose(Upsampler(3).process(low), _in_blocks(Upsampler(3), low, [1, 5, 160, 333]), atol=1e-6)


def test_speech_band_tone_keeps_its_level_and_alias_is_removed():
    down = Downsampler(3).process(_tone(1000, 48000))
    assert abs(np.abs(down[2000:]).max() - 1.0) < 0.01
    alias = Downsampler(3).process(_tone(12000, 48000))  # would fold to 4 kHz
    assert np.abs(alias[2000:]).max() < 0.001


def test_round_trip_delay_is_about_two_milliseconds():
    click = np.zeros(4800, np.float32)
    click[2400] = 1.0
    down, up = Downsampler(3), Upsampler(3)
    out = up.process(down.process(click))
    delay = int(np.argmax(np.abs(out))) - 2400
    assert delay == down.delay_input_samples + up.delay_output_samples
    assert delay / 48000 < 0.0025
