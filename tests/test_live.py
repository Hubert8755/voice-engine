import types

import numpy as np
import pytest

from voice_engine.enroll import speech_segments
from voice_engine import live
from voice_engine.live import DEVICE_RATE, NO_DEVICE, LiveSession, _Ring
from voice_engine.stream import Converter


def test_ring_returns_samples_in_order_across_the_wrap():
    ring = _Ring(8)
    out = np.empty(5, np.float32)
    ring.write(np.arange(6, dtype=np.float32))
    assert ring.read_into(out) == 5 and out.tolist() == [0, 1, 2, 3, 4]
    ring.write(np.arange(10, 16, dtype=np.float32))
    assert ring.read_into(out) == 5 and out.tolist() == [5, 10, 11, 12, 13]


def test_ring_gives_zeros_when_empty_and_drops_the_oldest_when_full():
    ring = _Ring(4)
    out = np.ones(3, np.float32)
    ring.write(np.array([7], np.float32))
    assert ring.read_into(out) == 1 and out.tolist() == [7, 0, 0]
    ring.write(np.arange(6, dtype=np.float32))
    assert len(ring) == 4
    ring.read_into(out)
    assert out.tolist() == [2, 3, 4]


def test_segments_drop_long_pauses_and_have_utterance_length():
    rng = np.random.default_rng(0)
    talk = lambda seconds: (rng.standard_normal(int(16000 * seconds)) * 0.1).astype(np.float32)
    pause = np.zeros(16000 * 5, np.float32)
    clip = np.concatenate([talk(14), pause, talk(13), pause, talk(2)])
    segments = speech_segments(clip)
    total = sum(map(len, segments)) / 16000
    assert 29 <= total <= 32  # 29 s of speech; each pause keeps 0.2 s at each side
    assert all(3 <= len(s) / 16000 <= 13 for s in segments)


def test_ring_discards_with_a_level_condition():
    ring = _Ring(16)
    ring.write(np.array([0.5, 0.5, 0.0, 0.0, 0.0], np.float32))
    assert not ring.discard(2, quiet_below=0.01) and len(ring) == 5
    assert ring.discard(2) and len(ring) == 3
    assert ring.discard(2, quiet_below=0.01) and len(ring) == 1


@pytest.mark.parametrize("samples", [320, 3200, 6400])
def test_segments_accept_a_very_short_clip(samples):
    clip = (np.random.default_rng(0).standard_normal(samples) * 0.1).astype(np.float32)
    assert sum(map(len, speech_segments(clip))) <= samples


def test_segments_are_empty_for_silence():
    assert speech_segments(np.zeros(16000 * 20, np.float32)) == []


def test_converter_refuses_settings_that_break_the_stream(tmp_path):
    with pytest.raises(ValueError):
        Converter(tmp_path, steps=0)
    with pytest.raises(ValueError):
        Converter(tmp_path, vocoder_context=1)


def _session(monkeypatch, jitter_ms: int = 0) -> tuple[LiveSession, list[float]]:
    """A session with no threads started, a stand-in converter, and a clock that the test moves."""
    clock = [1000.0]
    monkeypatch.setattr(live.time, "monotonic", lambda: clock[0])
    converter = types.SimpleNamespace(hop_samples=2560, latency_samples=1680, jitter_samples=jitter_ms * 16)
    session = LiveSession(converter, output_device=NO_DEVICE, input_samples=np.zeros(0, np.float32), reserve_ms=20.0)
    session._started_output = True
    return session, clock


def test_one_stall_is_one_dropout(monkeypatch):
    session, _ = _session(monkeypatch)
    block = np.zeros((480, 1), np.float32)
    for _ in range(5):  # the buffer stays empty for five callbacks
        session._on_output(block, 480, None, None)
    assert session._dropouts == 1 and session.reserve_ms == 25.0
    session._ring.write(np.zeros(960, np.float32))
    session._on_output(block, 480, None, None)
    session._ring.discard(480)
    session._on_output(block, 480, None, None)
    assert session._dropouts == 2


def test_surplus_trim_uses_the_lowest_point_of_an_uneven_output_cycle(monkeypatch):
    """The clear variant gives 120, 120, 240 ms for each 160 ms block: the fill before a block has a cycle of 80 ms."""
    session, clock = _session(monkeypatch, jitter_ms=80)
    ms = DEVICE_RATE // 1000
    surplus_ms, removed = 30, 0
    for block in range(40):  # 6.4 s
        fill = (20 + surplus_ms + (80, 40, 0)[block % 3]) * ms - removed
        session._ring = _Ring(DEVICE_RATE)
        session._ring.write(np.zeros(fill, np.float32))
        session._lowest_fill = fill
        clock[0] += 0.16
        session._trim_surplus()
        removed += fill - len(session._ring)
    assert session._trims == 1 and removed == surplus_ms * ms
