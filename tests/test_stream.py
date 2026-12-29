import shutil
from pathlib import Path

import numpy as np
import pytest

from voice_engine.echo import DELAY as ECHO_DELAY
from voice_engine.echo import EchoFilter
from voice_engine.stream import _GATE_CLOSED, _LEVEL_MOST, _LEVEL_TARGET, _SHIFT_LIMIT, _MATCH_FILTERS, _MATCH_HANN, Converter, _best_shift, shift_between, _Gate, _match_mel, _sharpen

MODELS = Path(__file__).parent.parent / "models"
VARIANTS = [d for d in ("fast", "balanced", "rich", "clear") if (MODELS / d / "meta.json").exists()]
OPTIONS = [{}, {"predict_lookahead": False}, {"align_joints": False}, {"mel_match": 1.0}, {"echo_filter": True}]
pytestmark = pytest.mark.skipif(not VARIANTS, reason="models are not exported")


def _speech_like(seconds: float) -> np.ndarray:
    rng = np.random.default_rng(1)
    t = np.arange(int(16000 * seconds)) / 16000
    return (0.2 * np.sin(2 * np.pi * 140 * t) * (1 + np.sin(2 * np.pi * 3 * t)) + 0.01 * rng.standard_normal(len(t))).astype(np.float32)


def _converter(variant: str, **options) -> Converter:
    converter = Converter(MODELS / variant, **options)
    converter.set_voice(np.random.default_rng(2).standard_normal(256).astype(np.float32) * 0.14)
    return converter


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("options", OPTIONS)
def test_block_size_does_not_change_the_output(variant, options):
    signal = _speech_like(3.0)
    whole = _converter(variant, **options).process(signal)
    converter = _converter(variant, **options)
    pieces, position, sizes, i = [], 0, [1, 37, 480, 1280, 2560, 333], 0
    while position < len(signal):
        pieces.append(converter.process(signal[position : position + sizes[i % len(sizes)]]))
        position += sizes[i % len(sizes)]
        i += 1
    pieces = np.concatenate(pieces)
    assert len(pieces) == len(whole)
    assert np.abs(pieces - whole).max() < 1e-3


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("options", OPTIONS)
def test_declared_latency_is_the_largest_gap_between_input_and_output(variant, options):
    if options.get("echo_filter"):
        pytest.skip("the echo filter delays the sound and not the count of the samples: see the test after this one")
    converter = _converter(variant, **options)
    signal = _speech_like(6.0)
    consumed = emitted = 0
    gaps = []
    for start in range(0, len(signal) - 80 + 1, 80):
        emitted += len(converter.process(signal[start : start + 80]))
        consumed += 80
        if emitted:
            gaps.append(consumed - emitted)
    hop = converter.hop_samples
    # Just before an encoder call, one hop of input has arrived with no new output.
    assert max(gaps) == converter.latency_samples + converter.jitter_samples + hop - 80
    assert min(gaps) == converter.latency_samples


def test_echo_filter_is_before_the_models_and_adds_its_delay():
    signal = _speech_like(3.0)
    plain, filtered = _converter(VARIANTS[0]), _converter(VARIANTS[0], echo_filter=True)
    assert filtered.latency_samples == plain.latency_samples + ECHO_DELAY
    assert np.array_equal(filtered.process(signal), plain.process(EchoFilter().process(signal)))
    filtered.echo_filter = False
    assert filtered.latency_samples == plain.latency_samples


@pytest.mark.parametrize("variant", VARIANTS)
def test_output_has_no_jump_after_forty_seconds(variant):
    converter = _converter(variant)
    signal = np.tile(_speech_like(1.0), 44)
    out = converter.process(signal)
    step = np.abs(np.diff(out))
    around_forty = step[int(39.5 * 16000) : int(40.5 * 16000)].max()
    assert around_forty <= 1.5 * step[int(20 * 16000) : int(39 * 16000)].max()


@pytest.mark.parametrize("variant", VARIANTS[:1])
def test_reset_gives_the_same_output_again(variant):
    converter, signal = _converter(variant), _speech_like(1.0)
    first = converter.process(signal)
    converter.reset()
    assert np.array_equal(first, converter.process(signal))


def test_best_shift_finds_the_position_where_a_pitched_sound_continues():
    period, start = 100, 800  # a 160 Hz tone at 16 kHz
    wav = np.sin(2 * np.pi * np.arange(2400) / period).astype(np.float32)
    for moved in (-30, 0, 20, 45):
        tail = wav[start + moved : start + moved + 160]
        shift, match = _best_shift(tail, wav, start)
        assert (shift - moved) % period == 0  # the same phase
        assert abs(shift) <= period // 2  # and the nearest position with that phase
        assert match > 0.99


def test_best_shift_does_not_move_a_sound_with_no_pitch():
    rng = np.random.default_rng(0)
    wav = rng.standard_normal(2400).astype(np.float32)
    shift, match = _best_shift(rng.standard_normal(160).astype(np.float32), wav, 800)
    assert shift == 0 and 0.0 <= match < 0.5
    assert _best_shift(np.zeros(160, np.float32), wav, 800) == (0, 0.0)


@pytest.mark.parametrize("variant", VARIANTS[:1])
def test_alignment_removes_the_level_dip_at_the_joints(variant):
    signal = _speech_like(6.0)
    dips = {}
    for align in (False, True):
        converter = _converter(variant, align_joints=align)
        blocks = [converter.process(signal[i : i + converter.hop_samples]) for i in range(0, len(signal), converter.hop_samples)]
        blocks = [b for b in blocks if len(b)]
        out, joints = np.concatenate(blocks), np.cumsum([len(b) for b in blocks])[:-1]
        loud = np.sqrt((out**2).mean())
        levels = []
        for j in joints[2:-2]:
            around = 0.5 * ((out[j - 160 : j] ** 2).mean() + (out[j + 160 : j + 320] ** 2).mean())
            if np.sqrt(around) > 0.3 * loud:
                levels.append(10 * np.log10((out[j : j + 160] ** 2).mean() / around))
        dips[align] = float(np.mean(levels))
    assert dips[True] > dips[False] + 0.5
    assert dips[True] > -1.0


def test_sharpen_makes_a_peak_across_the_bins_higher_and_keeps_a_flat_spectrum():
    flat = np.full((1, 80, 3), -0.4, np.float32)
    assert np.allclose(_sharpen(flat, 0.6), flat)
    peak = flat.copy()
    peak[0, 40, :] = 0.2
    sharp = _sharpen(peak, 0.6)
    assert np.allclose(sharp[0, 40], 0.2 + 0.6 * (0.2 - (0.2 - 0.4 - 0.4) / 3))
    assert np.all(sharp[0, 39] < -0.4) and np.all(sharp[0, 41] < -0.4)
    assert np.allclose(sharp[0, :38], -0.4) and np.allclose(sharp.mean(axis=1), peak.mean(axis=1), atol=1e-6)


def _mel_of(wav: np.ndarray) -> np.ndarray:
    """The mel spectrum that the vocoder gets, [bins, frames], with zeros before and after the signal."""
    frames = len(wav) // 160 + 1
    padded = np.concatenate((np.zeros(320, np.float32), wav, np.zeros(320, np.float32)))
    buffer = np.zeros((frames, 1024), np.float32)
    buffer[:, 192:832] = padded[np.arange(frames)[:, None] * 160 + np.arange(640)[None]] * _MATCH_HANN
    level = np.abs(np.fft.rfft(buffer, axis=1)) @ _MATCH_FILTERS
    return ((20 * np.log10(level) + 95) / 57.5 - 1).T.astype(np.float32)


def test_match_mel_keeps_a_sound_that_has_the_requested_spectrum():
    wav = _speech_like(0.13)
    assert np.allclose(_match_mel(wav, _mel_of(wav), 1.0), wav, atol=1e-5)


def test_match_mel_moves_the_spectrum_to_the_requested_spectrum():
    wav = _speech_like(0.5)
    wanted = _mel_of(wav)
    wanted[40:] += 6 / 57.5  # 6 dB more in the top half of the bins
    before = np.abs(_mel_of(wav) - wanted)[:, 2:-2].mean()
    full = np.abs(_mel_of(_match_mel(wav, wanted, 1.0)) - wanted)[:, 2:-2].mean()
    half = np.abs(_mel_of(_match_mel(wav, wanted, 0.5)) - wanted)[:, 2:-2].mean()
    assert full < 0.25 * before and full < half < before


def _talk(level: float, noise: float) -> np.ndarray:
    """Three seconds of noise, one second of a tone with a soft start, three seconds of noise."""
    rng = np.random.default_rng(3)
    sound = noise * rng.standard_normal(16000 * 7).astype(np.float32)
    t = np.arange(16000) / 16000
    sound[48000:64000] += (level * np.sin(2 * np.pi * 150 * t) * np.minimum(1, t / 0.05)).astype(np.float32)
    return sound


def _gains(sound: np.ndarray, block: int, delay: int = 880) -> np.ndarray:
    """The gain of the gate for each sample, when the output is `delay` samples later than the microphone."""
    gate, out, made = _Gate(), [], 0
    for start in range(0, len(sound), block):
        gate.hear(sound[start : start + block])
        ready = max(0, (start + block - delay) // 160 * 160 - made)
        out.append(gate.apply(np.ones(ready, np.float32), True))
        made += ready
    return np.concatenate(out)


# In loud noise, the gate opens when the soft start of the speech is 30 ms old and above the noise.
@pytest.mark.parametrize(("level", "noise", "start"), [(0.2, 0.002, 0), (0.02, 0.0002, 0), (0.2, 0.02, 480), (0.2, 0.0, 0)])
def test_gate_is_open_for_speech_and_closed_in_a_long_pause(level, noise, start):
    gains = _gains(_talk(level, noise), 640)
    assert gains[:16000].min() == 1  # the first second measures the noise
    assert np.abs(gains[32000:46000] - _GATE_CLOSED).max() < 1e-6
    assert gains[48000 + start : 64000].min() == 1  # the soft start of the speech is not cut
    assert gains[64000 : 64000 + 3200].min() == 1  # the end of a word stays
    assert np.abs(gains[64000 + 8000 : 104000] - _GATE_CLOSED).max() < 1e-6
    assert np.abs(np.diff(gains)).max() < 0.01  # no step in the gain


def _boosted(sound: np.ndarray, block: int) -> np.ndarray:
    gate = _Gate()
    return np.concatenate([gate.hear(sound[start : start + block], True) for start in range(0, len(sound), block)])


def _tone(level: float, seconds: float = 4.0) -> np.ndarray:
    """Half a second of quiet noise, then a tone. The gate knows that a sound is speech from the noise before it."""
    rng = np.random.default_rng(5)
    t = np.arange(int(16000 * seconds)) / 16000
    sound = level / 300 * rng.standard_normal(8000 + len(t))
    sound[8000:] += level * np.sin(2 * np.pi * 150 * t)
    return sound.astype(np.float32)


@pytest.mark.parametrize(("level", "gain"), [(0.02, (_LEVEL_TARGET / 0.0002) ** 0.5), (0.0005, _LEVEL_MOST), (0.5, 1.0)])
def test_input_level_moves_quiet_speech_to_the_usual_level(level, gain):
    sound = _tone(level)
    out = _boosted(sound, 480)
    assert np.array_equal(out[:12800], sound[:12800])  # no change in the first 0.3 s of speech
    assert np.allclose(out[-16000:], gain * sound[-16000:], rtol=0.02)
    ratio = np.abs(out[1600:]).reshape(-1, 160).max(axis=1) / np.abs(sound[1600:]).reshape(-1, 160).max(axis=1)
    assert ratio.min() > 0.999 and np.diff(ratio).max() < 0.03 * ratio.max()  # never quieter, and no step up


def test_input_level_goes_down_quickly_for_loud_speech():
    quiet = _tone(0.02)
    loud = _tone(0.4, 1.0)
    loud[:8000] = quiet[:8000]  # a pause with the same noise as before
    sound = np.concatenate((quiet, loud))
    out = _boosted(sound, 480)
    assert np.allclose(out[72000:80000], (_LEVEL_TARGET / 0.0002) ** 0.5 * sound[72000:80000], rtol=0.01)  # the gain stays in the pause
    assert np.abs(out).max() <= 1.0
    assert np.array_equal(out[80000 + 6400 :], sound[80000 + 6400 :])


def _boosted_from(level: float, sound: np.ndarray) -> np.ndarray:
    gate = _Gate()
    gate.reset(level)
    return np.concatenate([gate.hear(sound[start : start + 480], True) for start in range(0, len(sound), 480)])


def test_a_known_input_level_gives_the_gain_from_the_first_word():
    sound = _tone(0.02)
    gate = _Gate()
    assert gate.level == 0.0
    gate.hear(sound[: 8000 + 3200], True)
    assert gate.level == 0.0  # 0.2 s of speech is not sufficient
    gate.hear(sound[8000 + 3200 :], True)
    assert gate.level == pytest.approx(0.0002, rel=0.02)
    out = _boosted_from(gate.level, sound)
    # Also the first 0.3 s of speech. The level falls a little while the tone starts, so the gain is not constant.
    assert np.allclose(out, (_LEVEL_TARGET / 0.0002) ** 0.5 * sound, rtol=0.08, atol=1e-7)


def test_a_known_input_level_that_is_not_correct_moves_to_the_level_of_the_stream():
    quiet, loud = _tone(0.02), _tone(0.4)
    out = _boosted_from(0.0002, loud)  # the microphone is louder than before
    assert np.abs(out).max() <= 1.0
    assert np.array_equal(out[8000 + 4800 :], loud[8000 + 4800 :])  # no gain after 0.3 s of the loud speech
    out = _boosted_from(0.08, quiet)  # the microphone is quieter than before
    assert np.allclose(out[-16000:], (_LEVEL_TARGET / 0.0002) ** 0.5 * quiet[-16000:], rtol=0.02)
    ratio = np.abs(out[8000:]).reshape(-1, 160).max(axis=1) / np.abs(quiet[8000:]).reshape(-1, 160).max(axis=1)
    assert ratio[150] > 0.9 * ratio[-1]  # the full gain after 1.5 s of speech


def _bumped(at: int) -> np.ndarray:
    """Quiet speech (a tone that goes on and off) in quiet noise, with a loud bump of 50 ms at the sample `at`."""
    rng = np.random.default_rng(11)
    t = np.arange(16000 * 12) / 16000
    words = (np.sin(2 * np.pi * 2 * t) > 0) & (t > 1.5)
    sound = 0.0001 * rng.standard_normal(len(t)) + 0.005 * np.sin(2 * np.pi * 150 * t) * words
    sound[at : at + 800] += 0.8 * np.sin(2 * np.pi * 90 * t[:800])
    return sound.astype(np.float32)


@pytest.mark.parametrize(("at", "ready"), [(4000, 5.0), (16000 * 6 + 2000, 6.5)])
def test_a_bump_does_not_close_the_gate_on_quiet_speech(at, ready):
    sound = _bumped(at)
    gains = _gains(sound, 480)
    t = np.arange(len(gains)) / 16000
    speech = (np.sin(2 * np.pi * 2 * t) > 0) & (t > ready)
    assert np.abs(gains[speech] - 1).max() < 1e-6
    boosted = _boosted(sound, 480)
    last = slice(16000 * 11, 16000 * 12)
    assert np.abs(boosted[last]).max() > 0.5 * _LEVEL_MOST * 0.005  # the input gain is back, 6 dB or less from its value


def test_input_level_does_not_change_noise_without_speech():
    noise = 0.001 * np.random.default_rng(7).standard_normal(16000 * 6).astype(np.float32)
    assert np.array_equal(_boosted(noise, 480), noise)
    assert np.array_equal(_boosted(np.zeros(32000, np.float32), 480), np.zeros(32000, np.float32))


def test_input_level_does_not_depend_on_the_block_size_and_can_be_off():
    sound = np.concatenate((_talk(0.02, 0.0002), _tone(0.2, 1.0)))
    one = _boosted(sound, 160)
    for block in (1, 77, 333, 1280, len(sound)):
        assert np.array_equal(_boosted(sound, block), one)
    assert np.abs(one).max() > 5 * 0.02
    assert _Gate().hear(sound) is sound


def test_gate_does_not_close_between_words():
    sound = _talk(0.2, 0.002)
    sound[64000 + 3200 : 64000 + 19200] += sound[48000:64000]  # a second word 0.2 s after the first
    assert _gains(sound, 640)[48000 : 64000 + 19200].min() == 1


def test_gate_does_not_depend_on_the_block_size():
    sound = _talk(0.2, 0.002)
    whole = _gains(sound, 2560)
    for block in (1, 37, 160, 333):
        pieces = _gains(sound, block)
        assert np.array_equal(pieces[: len(whole)], whole[: len(pieces)])


@pytest.mark.parametrize("variant", VARIANTS)
def test_pause_after_speech_is_quiet(variant):
    rng = np.random.default_rng(4)
    signal = np.concatenate((_speech_like(3.0), np.zeros(16000 * 4, np.float32)))
    signal += 0.0005 * rng.standard_normal(len(signal)).astype(np.float32)
    with_gate = _converter(variant).process(signal)
    no_gate = _converter(variant, gate=False).process(signal)
    assert np.array_equal(with_gate[16000:40000], no_gate[16000:40000])
    pause = slice(48000 + 16000, 48000 + 56000)
    assert np.square(with_gate[pause]).mean() < np.square(no_gate[pause]).mean() * 10 ** (-2.9)


def _voice_vector() -> np.ndarray:
    return np.random.default_rng(2).standard_normal(256).astype(np.float32) * 0.14


@pytest.mark.parametrize("variant", VARIANTS)
def test_content_mean_counts_only_the_speech_frames(variant):
    converter = _converter(variant)
    signal = _speech_like(3.0)
    with_silence = np.concatenate((signal, np.zeros(16000 * 3, np.float32)))
    assert np.abs(converter.content_mean([with_silence]) - converter.content_mean([signal])).max() < 0.2
    with pytest.raises(ValueError):
        converter.content_mean([np.zeros(16000, np.float32)])


def test_content_shift_is_zero_when_the_speaker_has_the_content_mean_of_the_target():
    converter = _converter(VARIANTS[0])
    signal = _speech_like(3.0)
    plain = converter.process(signal)
    converter.set_voice(_voice_vector(), content_mean=converter.content_mean([signal]))
    converter.learn_speaker(signal, complete=True)
    assert np.abs(converter.process(signal) - plain).max() < 1e-3


@pytest.mark.parametrize("learn", [False, True])
def test_content_shift_changes_the_output_and_does_not_depend_on_the_block_size(learn):
    signal = _speech_like(3.0)
    plain = _converter(VARIANTS[0]).process(signal)

    def shifted() -> Converter:
        converter = _converter(VARIANTS[0])
        converter.set_voice(_voice_vector(), content_mean=converter.content_mean([signal]) + 0.5)
        if learn:
            converter.learn_speaker(signal)
            converter.reset()
        return converter

    whole = shifted().process(signal)
    assert np.abs(whole - plain).max() > 1e-2
    converter = shifted()
    pieces = np.concatenate([converter.process(signal[i : i + 777]) for i in range(0, len(signal), 777)])
    assert np.abs(pieces - whole).max() < 1e-3
    converter.reset()
    assert np.abs(converter.process(signal) - whole).max() < 1e-3


def test_speaker_state_of_one_stream_starts_the_next_stream_with_the_full_shift():
    signal = _speech_like(3.0)
    first = _converter(VARIANTS[0])
    target = first.content_mean([signal]) + 0.25  # a distance of 4, which is below the largest shift
    first.set_voice(_voice_vector(), content_mean=target)
    first.process(signal)
    total, count, peak = first.speaker
    assert count > 25 and peak > 0
    second = _converter(VARIANTS[0])
    second.set_voice(_voice_vector(), content_mean=target)
    cold = float(np.abs(second._shift()).max())
    second.speaker = first.speaker
    second.reset()
    assert cold == 0 and np.abs(second._shift()).max() > 0.1


def test_input_level_of_one_stream_starts_the_next_stream_with_its_gain():
    c = _converter("fast")
    c.set_voice(_voice_vector())
    quiet = 0.03 * _speech_like(3.0)
    first = c._gate.hear(quiet[:4800], True)  # what the models get
    c.reset()
    c.process(quiet)
    assert c.speech_level > 0.0
    c.input_level = c.speech_level
    c.reset()  # the value stays
    assert c.speech_level == c.input_level  # until the stream finds its own level
    second = c._gate.hear(quiet[:4800], True)
    assert np.abs(second).mean() > 1.5 * np.abs(first).mean()  # the first words are not quiet for the models
    c.auto_level = False
    c.reset()
    assert np.array_equal(c._gate.hear(quiet[:4800], True), quiet[:4800])  # no gain when the automatic level is off


def test_content_shift_has_a_largest_size_and_a_weight():
    signal = _speech_like(3.0)
    converter = _converter(VARIANTS[0])
    far = converter.content_mean([signal])
    far[0] += 40  # no voice is this far from the speaker
    converter.set_voice(_voice_vector(), content_mean=far)
    converter.learn_speaker(signal)
    converter.reset()
    full = converter._shift()
    assert 0.5 * _SHIFT_LIMIT < np.linalg.norm(full) <= _SHIFT_LIMIT + 1e-4
    converter.set_voice(_voice_vector(), content_mean=far, content_weight=0.25)
    assert np.allclose(converter._shift(), 0.25 * full, atol=1e-5)


def test_shift_between_moves_toward_the_target_and_has_a_largest_size():
    speaker, near, far = np.zeros(256), np.zeros(256), np.zeros(256)
    near[0], far[0] = 2.0, 40.0
    assert np.allclose(shift_between(near, speaker, 0.5)[0], 1.0)
    assert np.isclose(np.linalg.norm(shift_between(far, speaker, 1.0)), _SHIFT_LIMIT)
    assert np.isclose(np.linalg.norm(shift_between(far, speaker, 0.25)), 0.25 * _SHIFT_LIMIT)
    assert shift_between(near, speaker, 1.0).dtype == np.float32


def test_strength_changes_the_decoder_vector_and_not_the_timbre_slots():
    converter = Converter(MODELS / VARIANTS[0])
    converter.set_voice(_voice_vector())
    plain = {name: value.copy() for name, value in converter._voice.items()}
    converter.set_voice(_voice_vector(), strength=1.3)
    assert np.allclose(converter._voice["spks"], 1.3 * plain["spks"])
    assert np.array_equal(converter._voice["k_mem"], plain["k_mem"])
    assert np.array_equal(converter._voice["v_mem"], plain["v_mem"])
    converter.set_voice(_voice_vector(), memory_strength=1.3)
    assert np.array_equal(converter._voice["spks"], plain["spks"])
    assert not np.allclose(converter._voice["v_mem"], plain["v_mem"])


def test_a_trained_decoder_replaces_the_standard_decoder_for_one_voice(tmp_path):
    variant, signal = VARIANTS[0], _speech_like(2.0)
    folder = tmp_path / "trained"
    folder.mkdir()
    for name in ("dit.int8.onnx", "gtm.onnx"):
        shutil.copy2(MODELS / variant / name, folder / name)
    standard = Converter(MODELS / variant)
    standard.set_voice(_voice_vector())
    converter = Converter(MODELS / variant)
    converter.set_voice(_voice_vector(), decoder=folder)
    assert converter._decoder[0] == folder
    assert np.array_equal(converter.process(signal), standard.process(signal))
    converter.set_voice(_voice_vector())
    assert converter._decoder[0] is None and converter._decoder[1] is converter._session["dit"]


def test_content_frames_are_at_the_decoder_frame_rate_and_keep_the_options():
    converter = _converter(VARIANTS[0])
    frames = converter.content_frames(_speech_like(3.0))
    assert frames.shape[1] == 256 and 250 <= len(frames) <= 320
    assert converter.predict_lookahead
