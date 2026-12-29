import numpy as np

from voice_engine.echo import DELAY, HOP, EchoFilter


def _speech_like(seconds: float, seed: int) -> np.ndarray:
    """Noise in syllables: 4 for each second, with a different sound for each syllable."""
    rng = np.random.default_rng(seed)
    out = np.zeros(int(16000 * seconds))
    for start in range(0, len(out) - 4000, 4000):
        spectrum = np.fft.rfft(rng.standard_normal(2400))
        spectrum *= np.exp(-0.5 * ((np.arange(len(spectrum)) - rng.integers(50, 600)) / 80.0) ** 2)
        out[start : start + 2400] = np.fft.irfft(spectrum, 2400) * np.hanning(2400)
    return 0.2 * out / np.abs(out).max()


def _room(dry: np.ndarray, seconds: float = 0.5) -> np.ndarray:
    rng = np.random.default_rng(1)
    t = np.arange(int(16000 * seconds)) / 16000
    tail = rng.standard_normal(len(t)) * np.exp(-6.91 * t / seconds)
    tail[:320] = 0  # the echo starts 20 ms after the direct sound
    tail *= 0.7 / np.sqrt((tail**2).sum())
    tail[0] = 1
    return np.convolve(dry, tail)[: len(dry)]


def _run(sound: np.ndarray, block: int) -> np.ndarray:
    echo = EchoFilter()
    return np.concatenate([echo.process(sound[start : start + block]) for start in range(0, len(sound), block)])


def test_the_output_does_not_depend_on_the_block_size():
    sound = _room(_speech_like(3, 0))
    one = _run(sound, HOP)
    assert len(one) == len(sound) // HOP * HOP
    for block in (1, 77, 640, 2560, len(sound)):
        assert np.array_equal(_run(sound, block), one)


def test_sound_without_echo_keeps_its_energy_and_is_later_by_the_delay():
    dry = _speech_like(6, 2)
    out = _run(dry, 640)
    error = out[DELAY:] - dry[: len(out) - DELAY]
    assert (error**2).sum() < 0.3 * (dry**2).sum()  # measured: 0.19 to 0.24 for this sound, which is harder than speech
    silence = _run(np.zeros(16000), 640)
    assert np.array_equal(silence, np.zeros(16000, np.float32))


def test_the_filter_removes_a_part_of_the_echo():
    dry = _speech_like(20, 3)
    wet = _room(dry)
    out = _run(wet, 640)
    late = slice(16000 * 10, len(out) - DELAY)  # after 10 seconds, the filter knows the room
    before = ((wet - dry)[late] ** 2).sum()
    after = ((out[DELAY:][late] - dry[late]) ** 2).sum()
    assert after < 0.85 * before  # measured: 0.78. The filter cannot remove the echo of the first 32 ms


def test_reset_forgets_the_room():
    wet = _room(_speech_like(4, 4))
    echo = EchoFilter()
    first = echo.process(wet)
    echo.reset()
    assert np.array_equal(echo.process(wet), first)
