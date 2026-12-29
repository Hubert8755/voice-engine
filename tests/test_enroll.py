import shutil
import subprocess

import numpy as np
import pytest

from voice_engine import enroll
from voice_engine.enroll import SAMPLE_RATE, SegmentSample, SpeakerEncoder, Voice, clip_files, load_clip, spread


class _FakeEncoder(SpeakerEncoder):
    """Gives each segment a vector that depends only on its level, with no model."""

    equalize_amount = 0.0  # the equalizer changes the level of the test noise

    def __init__(self) -> None:
        self.embedded = 0

    def embed(self, samples: np.ndarray) -> np.ndarray:
        self.embedded += 1
        vector = np.zeros(256, np.float32)
        vector[0 if np.abs(samples).mean() < 0.2 else 1] = 1.0
        return vector


def _talk(seconds: float, level: float = 0.1, seed: int = 0) -> np.ndarray:
    return (np.random.default_rng(seed).standard_normal(int(16000 * seconds)) * level).astype(np.float32)


def test_clip_files_gives_the_media_files_of_a_folder_in_name_order(tmp_path):
    (tmp_path / "deep").mkdir()
    for name in ("b.mp3", "a.MP3", "notes.txt", "deep/c.wav"):
        (tmp_path / name).write_bytes(b"x")
    single = tmp_path / "notes.txt"
    names = [file.relative_to(tmp_path).as_posix() for file in clip_files([tmp_path, single])]
    assert names == ["a.MP3", "b.mp3", "deep/c.wav", "notes.txt"]  # a file that the caller names stays


def test_clip_files_finds_media_files_of_all_types_in_a_folder(tmp_path):
    files = {"call.amr": b"x", "video.3gp": b"x", "notes.txt": b"\xff\xfeh\x00i\x00", "picture.webp": b"RIFF\x10\x00\x00\x00WEBPVP8 ",
             "message": b"\x00\x00\x00\x1cftypM4A \x00\x00", "attachment.bin": b"OggS\x00\x02", "old.dat": b"RIFF\x10\x00\x00\x00WAVEfmt ",
             "song.unknown": b"\xff\xfb\x90\x00", "empty": b""}
    for name, content in files.items():
        (tmp_path / name).write_bytes(content)
    names = [file.name for file in clip_files([tmp_path])]
    assert names == ["attachment.bin", "call.amr", "message", "old.dat", "song.unknown", "video.3gp"]


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="FFmpeg is not installed")
@pytest.mark.parametrize("name, options", [
    ("voice message.m4a", ["-c:a", "aac", "-ar", "24000"]),
    ("voice note.opus", ["-c:a", "libopus", "-ar", "48000"]),
    ("call.amr", ["-c:a", "libopencore_amrnb", "-ar", "8000", "-b:a", "12.2k"]),
    ("music.wma", ["-c:a", "wmav2"]),
    ("clip.mkv", ["-c:a", "flac"]),
    ("attachment", ["-c:a", "aac", "-f", "mp4"]),  # a name with no type, as some programs save it
])
def test_load_clip_reads_each_type_of_audio_file(tmp_path, name, options):
    file = tmp_path / name
    made = subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "sine=frequency=300:duration=2", "-ac", "1", *options, "-y", str(file)],
                          capture_output=True, check=False)
    if made.returncode != 0:
        pytest.skip(f"this FFmpeg cannot write the type: {made.stderr.decode(errors='replace').strip()[:80]}")
    samples = load_clip(file)
    assert abs(len(samples) - 2 * SAMPLE_RATE) < 0.1 * SAMPLE_RATE
    spectrum = np.abs(np.fft.rfft(samples[4000:20000]))
    assert abs(int(np.argmax(spectrum)) - 300) <= 2  # the bins are 1 Hz apart
    assert clip_files([tmp_path]) == [file]


def test_load_clip_tells_the_file_when_it_is_not_audio(tmp_path):
    file = tmp_path / "notes.m4a"
    file.write_text("these are words, not sound")
    with pytest.raises(ValueError, match="notes.m4a"):
        load_clip(file)


def test_enroll_uses_the_speech_of_all_clips():
    encoder = _FakeEncoder()
    voice = encoder.enroll(_talk(20, seed=i) for i in range(3))
    assert 58 <= voice.seconds_used <= 61
    assert voice.segments == encoder.embedded >= 6
    assert voice.consistency == pytest.approx(1.0)


def test_enroll_drops_the_segments_of_a_different_voice():
    encoder = _FakeEncoder()
    voice = encoder.enroll([_talk(40), _talk(8, level=0.5)])  # the loud clip gets the other vector
    assert voice.embedding[0] == pytest.approx(1.0) and voice.embedding[1] == 0.0
    assert 39 <= voice.seconds_used <= 41


class _TwoPersonEncoder(SpeakerEncoder):
    """The quiet person gets one vector and the loud person a different vector. Sound with the two persons gets a vector between them."""

    equalize_amount = 0.0

    def __init__(self) -> None:
        pass

    def embed(self, samples: np.ndarray) -> np.ndarray:
        frames = samples[: len(samples) // 1600 * 1600].reshape(-1, 1600)
        loud = float((np.sqrt((frames**2).mean(axis=1)) > 0.25).mean())
        vector = np.zeros(256, np.float32)
        vector[:2] = (1, 0) if loud < 0.1 else (0, 1) if loud > 0.9 else (0.7, 0.7)
        return vector


def _two_persons() -> np.ndarray:
    """50 seconds: a quiet person, and a loud person who speaks two times for 4 seconds."""
    parts = [_talk(14, seed=0), _talk(4, 0.5, 1), _talk(14, seed=2), _talk(4, 0.5, 3), _talk(14, seed=4)]
    return np.concatenate(parts)


def test_enroll_keeps_the_person_who_speaks_the_most(monkeypatch):
    voice = _TwoPersonEncoder().enroll(_two_persons())
    assert 6 <= voice.seconds_other <= 13
    assert voice.seconds_used == pytest.approx(50 - voice.seconds_other, abs=0.5)
    monkeypatch.setattr(enroll, "_EXAMINE_BELOW", -1.0)  # no clip is examined
    blend = _TwoPersonEncoder().enroll(_two_persons())
    assert blend.seconds_other == 0
    assert voice.embedding[1] / voice.embedding[0] < 0.7 * blend.embedding[1] / blend.embedding[0]


def test_enroll_keeps_the_person_of_the_clips_with_one_person():
    loud_most = np.concatenate([_talk(4, seed=0), _talk(14, 0.5, 1), _talk(4, seed=2), _talk(14, 0.5, 3), _talk(4, seed=4)])
    voice = _TwoPersonEncoder().enroll(loud_most)
    assert voice.embedding[1] > 5 * voice.embedding[0]  # the loud person speaks the most
    voice = _TwoPersonEncoder().enroll([_talk(20, seed=5), loud_most])
    assert voice.embedding[0] > 5 * voice.embedding[1]  # the quiet person is alone in the first clip
    assert 25 <= voice.seconds_other <= 30


def test_enroll_gives_only_the_kept_segments_to_on_segment():
    got = []
    voice = _TwoPersonEncoder().enroll(_two_persons(), on_segment=got.append)
    assert sum(map(len, got)) / SAMPLE_RATE == pytest.approx(voice.seconds_used, abs=0.5)


def test_main_person_gives_the_speech_of_one_person():
    encoder = _TwoPersonEncoder()
    clip = _two_persons()
    most = encoder.main_person(clip)
    assert 37 * SAMPLE_RATE <= len(most) <= 44 * SAMPLE_RATE
    loud = np.zeros(256, np.float32)
    loud[1] = 1.0
    other = encoder.main_person(clip, like=loud)
    assert 4 * SAMPLE_RATE <= len(other) <= 13 * SAMPLE_RATE
    assert np.abs(other).mean() > 2 * np.abs(most).mean()
    alone = _talk(30)
    assert encoder.main_person(alone) is alone


def test_main_group_does_not_divide_one_person_and_ignores_a_little_noise():
    rng = np.random.default_rng(0)
    person = np.zeros(256)
    person[0] = 1.0
    one = person + 0.03 * rng.standard_normal((30, 256))
    assert enroll._main_group(one).all()
    noise = np.zeros(256)
    noise[5] = 1.0
    with_noise = np.concatenate([one, noise[None] + 0.01 * rng.standard_normal((1, 256))])
    assert enroll._main_group(with_noise).all()
    second = np.zeros(256)
    second[9] = 1.0
    two = np.concatenate([one, second + 0.03 * rng.standard_normal((10, 256))])
    assert enroll._main_group(two).tolist() == [True] * 30 + [False] * 10
    assert enroll._main_group(two, like=second).tolist() == [False] * 30 + [True] * 10


def test_enroll_ignores_a_clip_with_no_speech_and_fails_when_no_clip_has_speech():
    assert _FakeEncoder().enroll([np.zeros(16000 * 5, np.float32), _talk(10)]).segments >= 1
    with pytest.raises(ValueError, match="less than 1 second"):
        _FakeEncoder().enroll([np.zeros(16000 * 5, np.float32), _talk(0.5)])


def test_spread_takes_items_at_equal_distances():
    assert spread(list(range(10)), None) == list(range(10))
    assert spread(list(range(10)), 20) == list(range(10))
    assert spread(list(range(10)), 4) == [0, 3, 6, 9]
    assert spread(list(range(10)), 1) == [5]


def test_enroll_limits_the_segments_of_each_clip_and_reports_all_the_speech():
    encoder = _FakeEncoder()
    voice = encoder.enroll([_talk(60), _talk(15, seed=1)], segments_per_clip=3)
    assert encoder.embedded == voice.segments == 5  # 3 of the long clip, the 2 of the short clip
    assert 73 <= voice.seconds_found <= 76
    assert voice.seconds_used < 50


def test_a_profile_from_an_older_version_loads(tmp_path):
    path = tmp_path / "old.npz"
    np.savez(path, embedding=np.ones(256, np.float32), seconds_used=58.0, segments=8, consistency=0.93)
    voice = Voice.load(path)
    assert voice.seconds_found == 58.0
    voice.save(path)
    assert Voice.load(path).segments == 8


def test_segment_sample_keeps_a_limited_number_spread_across_all_segments():
    sample = SegmentSample(most=4)
    for i in range(23):
        sample.add(np.full(1, i, np.float32))
    kept = [int(segment[0]) for segment in sample.segments]
    assert kept == [0, 8, 16]
    few = SegmentSample(most=4)
    for i in range(3):
        few.add(np.full(1, i, np.float32))
    assert len(few.segments) == 3


def test_enroll_gives_each_used_segment_to_on_segment():
    seen = []
    voice = _FakeEncoder().enroll(_talk(30), on_segment=seen.append)
    assert len(seen) == voice.segments


def test_profile_keeps_the_content_means(tmp_path):
    voice = Voice(np.ones(256, np.float32), 60.0, 8, 0.9, 60.0, {"7x4": np.arange(256, dtype=np.float32)})
    voice.save(tmp_path / "voice.npz")
    loaded = Voice.load(tmp_path / "voice.npz")
    assert list(loaded.content) == ["7x4"]
    assert np.array_equal(loaded.content["7x4"], np.arange(256))


def test_seconds_person_is_the_speech_without_the_second_person():
    voice = Voice(np.ones(256, np.float32), 40.0, 8, 0.9, seconds_found=77.0, seconds_other=31.0)
    assert voice.seconds_person == 46.0
    assert Voice(np.ones(256, np.float32), 40.0, 8, 0.9, seconds_found=60.0).seconds_person == 60.0


def _colored_noise(gain_db: np.ndarray, seconds: float = 20.0) -> np.ndarray:
    """Noise with the mean speech spectrum plus `gain_db`, which has one value for each bin of the equalizer."""
    count = int(seconds * 16000)
    spectrum = np.fft.rfft(np.random.default_rng(5).standard_normal(count))
    bins = np.arange(len(spectrum)) * 16000 / count
    curve = np.interp(bins, np.arange(257) * 31.25, enroll._EQ_MEAN + gain_db)
    return (np.fft.irfft(spectrum * 10 ** (curve / 20), count) * 0.001).astype(np.float32)


def _shape(samples: np.ndarray) -> np.ndarray:
    shape = enroll._smooth(10 * np.log10((np.abs(enroll._stft(samples)) ** 2).sum(axis=0)), 15)
    return shape - shape[enroll._EQ_LEVEL_BINS].mean() - enroll._EQ_MEAN


def test_equalize_keeps_speech_that_has_the_mean_spectrum():
    clip = _colored_noise(np.zeros(257))
    out = enroll.equalize([clip], 1.0)[0]
    assert len(out) == len(clip)
    assert np.abs(_shape(out)[4:250]).max() < 1.5  # the smooth curve has this error near the peak at 400 Hz
    assert np.abs(out[1000:-1000] - clip[1000:-1000]).max() < 0.1 * np.abs(clip).max()


@pytest.mark.parametrize(("amount", "left"), [(1.0, 0.0), (0.5, 0.5), (0.0, 1.0)])
def test_equalize_removes_a_part_of_the_color_of_a_recording(amount, left):
    color = 8 * np.sin(np.arange(257) / 257 * 2 * np.pi)  # +8 dB near 2 kHz, -8 dB near 6 kHz
    clip = _colored_noise(color)
    parts = [clip[:100000], clip[100000:]]
    out = np.concatenate(enroll.equalize(parts, amount))
    centre = color - color[enroll._EQ_LEVEL_BINS].mean()
    assert np.abs(_shape(out) - left * centre)[8:250].max() < 2.0


def test_equalize_does_not_change_a_segment_that_is_too_short():
    short = np.ones(100, np.float32)
    assert enroll.equalize([short], 1.0)[0] is short


def test_quick_gives_a_profile_from_8_seconds_of_speech():
    encoder = _FakeEncoder()
    voice = encoder.quick(_talk(20))
    assert encoder.embedded == 2 and voice.segments == 2
    assert voice.seconds_used == 8.0 and 19 < voice.seconds_found <= 20
    assert encoder.quick(_talk(5)).seconds_used == 4.0  # one short segment
    assert encoder.quick(_talk(0.5)) is None


def test_enroll_gives_a_profile_at_3_segments_and_the_complete_profile_at_the_end():
    seen = []
    voice = _FakeEncoder().enroll(_talk(60), on_interim=seen.append)
    assert seen[0].segments == 3 and voice.segments > 3
    assert seen[0].seconds_used < voice.seconds_used and seen[0].seconds_found == voice.seconds_found


def test_load_clip_reads_only_the_start_when_it_gets_a_time(tmp_path):
    import soundfile as sf

    file = tmp_path / "long.wav"
    sf.write(file, _talk(6), SAMPLE_RATE)
    assert abs(len(load_clip(file, 2.0)) - 2 * SAMPLE_RATE) <= 0.02 * SAMPLE_RATE
    assert abs(len(load_clip(file)) - 6 * SAMPLE_RATE) <= 0.02 * SAMPLE_RATE
