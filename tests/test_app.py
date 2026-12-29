"""The window, with a stand-in for the sound card. No test plays or records sound."""
import os
import threading
import time
from pathlib import Path

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QSettings, Qt  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from voice_engine import app as app_module  # noqa: E402
from voice_engine import library  # noqa: E402
from voice_engine.enroll import Voice  # noqa: E402
from voice_engine.live import NO_DEVICE, LiveSession  # noqa: E402

pytestmark = pytest.mark.skipif("fast" not in library.installed_variants(), reason="models are not exported")


def _speech_like(seconds: float, rate: int) -> np.ndarray:
    rng = np.random.default_rng(1)
    t = np.arange(int(rate * seconds)) / rate
    return (0.2 * np.sin(2 * np.pi * 140 * t) * (1 + np.sin(2 * np.pi * 3 * t)) + 0.01 * rng.standard_normal(len(t))).astype(np.float32)


class FakeSound(app_module.Sound):
    """A clock in the place of the sound card, and a fixed signal in the place of the microphone."""

    def __init__(self) -> None:
        super().__init__()
        self.sessions = []
        self.played = []
        self.is_playing = False
        self.recording = np.zeros(0, np.float32)
        self.cable = ""  # the Windows id of the microphone end of the virtual cable
        self.microphones = ["headset", "headset", "array"]  # the default microphones of Windows
        self.microphone_changes = 0

    def devices(self):
        devices = [(3, "input", "Microphone", "Windows WASAPI"), (5, "output", "Headphones", "Windows WASAPI"),
                   (7, "output", "Speakers (Realtek)", "Windows WASAPI")]
        if self.cable:
            devices += [(8, "output", "CABLE In 16ch (VB-Audio Virtual Cable)", "Windows WASAPI"),
                        (9, "output", "CABLE Input (VB-Audio Virtual Cable)", "Windows WASAPI"),
                        (11, "input", "CABLE Output (VB-Audio Virtual Cable)", "Windows WASAPI")]
        return devices, (3, 5)

    def cable_microphone(self) -> str:
        return self.cable

    def default_microphones(self) -> list[str]:
        return list(self.microphones)

    def set_default_microphones(self, endpoints) -> None:
        self.microphone_changes += 1
        self.microphones = [new or old for new, old in zip(endpoints, self.microphones)]

    def refresh(self) -> None:
        pass

    def open_session(self, converter, input_device, output_device):
        session = LiveSession(converter, output_device=NO_DEVICE, input_samples=_speech_like(3.0, 48000))
        session.devices = (input_device, output_device)
        session.start()
        self.sessions.append(session)
        return session

    def record(self, device) -> None:
        pass

    def record_level(self) -> float:
        return 0.5

    def record_stop(self) -> np.ndarray:
        return self.recording

    def play(self, samples, rate, device) -> None:
        self.played.append((samples, rate, device))
        self.is_playing = True

    def play_stop(self) -> None:
        self.is_playing = False

    def playing(self) -> bool:
        return self.is_playing


@pytest.fixture(scope="module")
def qt():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def voices(tmp_path, monkeypatch):
    """A voices folder with the profiles `anna` and `ben`."""
    folder = tmp_path / "voices"
    monkeypatch.setattr(library, "VOICES", folder)
    monkeypatch.setattr(library, "can_train", lambda: False)  # a test must not start the training tool
    rng = np.random.default_rng(3)
    for name, seconds in (("anna", 200.0), ("ben", 50.0)):
        Voice(rng.standard_normal(256).astype(np.float32) * 0.14, seconds, 10, 0.9, seconds,
              sources=[str(tmp_path / f"{name}.mp3")]).save(folder / f"{name}.npz")
    return folder


@pytest.fixture
def window(qt, voices, tmp_path):
    settings = QSettings(str(tmp_path / "app.ini"), QSettings.Format.IniFormat)
    window = app_module.MainWindow(FakeSound(), settings)
    yield window
    window.close()


def _wait(condition, seconds: float = 30.0) -> None:
    deadline = time.monotonic() + seconds
    while not condition():
        assert time.monotonic() < deadline, "the window did not get there in time"
        QApplication.processEvents()
        time.sleep(0.01)


def test_the_window_lists_the_voices_and_the_devices(window):
    assert window.voice_list.names() == ["anna", "ben"] and window.voice_name() == "anna"
    assert window.input_box.itemText(0) == "Default: Microphone"
    assert [window.output_box.itemData(i) for i in range(window.output_box.count())] == ["", "Headphones", "Speakers (Realtek)"]
    assert window.start_button.isEnabled() and window.start_button.text() == "Start"
    assert not window.output_note.text()
    window.output_box.setCurrentIndex(2)
    assert "headphones" in window.output_note.text()


def test_a_job_gives_its_result_in_the_thread_of_the_window(window):
    seen = []
    window._start_job("convert", lambda job: threading.current_thread().name,
                      lambda name: seen.append((name, threading.current_thread() is threading.main_thread())),
                      lambda text: seen.append(text))
    _wait(lambda: seen)
    assert seen == [("voice-job", True)] and window._engine_job is None


def test_dropped_files_become_a_new_voice_with_a_free_name(window, tmp_path, monkeypatch):
    clip = tmp_path / "anna.mp3"
    clip.write_bytes(b"x")
    got = []

    def enroll(files, progress=None, cancelled=None, **options):
        got.append(files)
        progress(0.5, "Recording 1 of 1")
        voice = Voice(np.ones(256, np.float32), 61.0, 8, 0.91, 61.0, sources=[str(file) for file in files])
        return library.Enrollment(voice, len(files), [], 1.0)

    monkeypatch.setattr(library, "enroll_files", enroll)
    window.add_voice([clip])
    assert window.enroll_row.isVisibleTo(window) and not window.browse_button.isEnabled()
    _wait(lambda: window._enroll_job is None)
    assert got == [[clip]]
    assert window.voice_name() == "anna 2" and library.profile_path("anna 2").exists()
    assert "ready" in window.enroll_text.text() and "More speech" in window.enroll_text.text()
    assert not window.enroll_row.isVisibleTo(window)


def test_more_recordings_go_to_the_voice_with_its_earlier_recordings(window, tmp_path, monkeypatch):
    first, more = tmp_path / "ben.mp3", tmp_path / "ben2.mp3"
    first.write_bytes(b"x")
    more.write_bytes(b"x")
    got = []

    def enroll(files, progress=None, cancelled=None, **options):
        got.append(files)
        return library.Enrollment(Voice(np.ones(256, np.float32), 130.0, 16, 0.9, 130.0, sources=[str(f) for f in files]), 2, [], 1.0)

    monkeypatch.setattr(library, "enroll_files", enroll)
    window.add_voice([more], into="ben")
    _wait(lambda: window._enroll_job is None)
    assert got == [[first, more]] and window.voice_name() == "ben"
    assert library.load_voice("ben").sources == [str(first), str(more)]


def test_an_enrollment_error_shows_its_text(window, tmp_path, monkeypatch):
    clip = tmp_path / "noise.mp3"
    clip.write_bytes(b"x")

    def enroll(files, progress=None, cancelled=None, **options):
        raise ValueError("The audio has less than 1 second of speech.")

    monkeypatch.setattr(library, "enroll_files", enroll)
    window.add_voice([clip])
    _wait(lambda: window._enroll_job is None)
    assert window.enroll_text.text() == "The audio has less than 1 second of speech."
    assert window.voice_list.names() == ["anna", "ben"]


def test_start_and_stop_run_a_live_session_and_keep_the_speaker_measurement(window, voices):
    window.toggle_live()
    assert not window.start_button.isEnabled()
    _wait(lambda: window._session is not None)
    session = window.sound.sessions[0]
    assert session.devices == (3, 5)
    assert window.start_button.text() == "Stop" and window.test_button.isEnabled() and not window.convert_button.isEnabled()
    _wait(lambda: session.input_finished)
    _wait(lambda: window.status.text().startswith("Live with the voice 'anna'. Delay"))
    used = []
    real_use = library.use_voice
    library.use_voice = lambda target, voice, *more: (used.append(target), real_use(target, voice, *more))
    try:
        window.voice_list.pick(window.voice_list.item(1))  # the user puts the check mark on ben
    finally:
        library.use_voice = real_use
    assert window.voice_name() == "ben" and used == [window._converter]  # immediate, with no new session
    assert window._session is session
    window._last_stats = 0.0
    window._tick()
    assert window.status.text().startswith("Live with the voice 'ben'.")
    window.toggle_live()
    assert window._session is None and window.start_button.text() == "Start"
    assert not session.running()
    assert list(voices.glob(".speaker-*.npz"))
    assert [voice.name for voice in library.list_voices()] == ["anna", "ben"]  # the measurement is not a voice


def test_a_speaker_measurement_of_an_older_format_is_not_used(voices):
    class Target:
        content_key = "7x4"
        speaker = (np.zeros(256), 0, 0.0)
        input_level = speech_level = 0.0

    target = Target()
    np.savez(voices / ".speaker-7x4.npz", total=np.ones(256), count=500)  # from before the automatic input level
    library.load_speaker(target)
    assert target.speaker[1] == 0
    target.speaker = (np.full(256, 2.0), 40, 0.5)
    target.speech_level = 0.0003  # the stream found this level
    library.save_speaker(target)
    target.speaker = (np.zeros(256), 0, 0.0)
    library.load_speaker(target)
    assert target.speaker[1] == 40 and np.all(target.speaker[0] == 2.0)
    assert target.input_level == pytest.approx(0.0003)  # the next session starts with the level of this one


def test_the_echo_check_box_sets_the_converter_and_starts_the_session_again(window):
    assert not window.echo_check.isChecked()
    window.toggle_live()
    _wait(lambda: window._session is not None)
    first = window._session
    assert not window._cache[1].echo_filter
    window.echo_check.setChecked(True)
    _wait(lambda: window._session is not None and window._session is not first)
    assert window._cache[1].echo_filter and not first.running()
    assert window._settings.value("echo_filter") == "1"
    window.toggle_live()
    _wait(lambda: window._session is None)


def test_a_different_quality_starts_the_session_again(window):
    if window.quality_box.count() < 2:
        pytest.skip("only one variant is exported")
    window.toggle_live()
    _wait(lambda: window._session is not None)
    first = window._session
    window.quality_box.setCurrentIndex(1)
    _wait(lambda: window._session is not None and window._session is not first)
    assert window._cache[0] == window.quality_box.itemData(1) and not first.running()


def test_a_file_becomes_a_wav_file_in_the_voice_next_to_it(window, tmp_path):
    import soundfile as sf

    source = tmp_path / "talk.wav"
    sf.write(source, _speech_like(2.0, 16000), 16000)
    (tmp_path / "talk (anna).wav").write_bytes(b"earlier")
    window.convert_file(source)
    assert window.convert_row.isVisibleTo(window)
    _wait(lambda: window._engine_job is None)
    output = tmp_path / "talk (anna) 2.wav"
    assert window.result_text.text() == f"Saved {output.name}."
    samples, rate = sf.read(output)
    assert rate == 16000 and abs(len(samples) - 32000) <= 1600 and np.abs(samples).max() > 0.01
    assert window.play_button.isVisibleTo(window) and window.show_button.isVisibleTo(window)
    window.toggle_play()
    assert window.sound.played[0][1:] == (16000, 5)
    window.toggle_play()
    assert not window.sound.is_playing


def test_a_test_recording_plays_in_the_voice(window):
    window.toggle_test()
    assert window.test_button.text() == "Stop the recording" and not window.start_button.isEnabled()
    window._tick()
    assert window.status.text().startswith("Recording.") and window.meters[0].value() > 40
    window.sound.recording = _speech_like(2.0, 48000)
    window.toggle_test()
    _wait(lambda: window.sound.played)
    samples, rate, device = window.sound.played[0]
    assert rate == 16000 and device == 5 and abs(len(samples) - 32000) <= 1600
    assert "test" in window.result_text.text()


def test_a_test_while_a_voice_is_live_plays_the_voice_that_the_programs_get(window):
    window.toggle_live()
    _wait(lambda: window._session is not None)
    session, before = window._session, len(window.sound.played)
    window.toggle_test()
    assert window.test_button.text() == "Stop the recording" and not window.play_button.isEnabled()
    window._last_stats = 0.0
    window._tick()
    assert "Recording." in window.status.text() and window.status.text().startswith("Live with the voice")
    _wait(lambda: sum(len(block) for block in session.played) >= 72000)
    window.toggle_test()
    samples, rate, device = window.sound.played[before]
    assert rate == 48000 and device == 5 and len(samples) >= 72000 and np.abs(samples).max() > 0.01
    assert session.played is None and window._session is session  # the voice stays live
    assert "test" in window.result_text.text() and window.test_button.text() == "Record a test"
    window.sound.play_stop()

    window.toggle_test()  # a test that the end of the live voice stops is kept, and does not play
    _wait(lambda: sum(len(block) for block in session.played) >= 52800)
    window.toggle_live()
    assert window._session is None and window._live_test_since is None
    assert len(window.sound.played) == before + 1 and len(window._result[0]) >= 52800

    window.toggle_live()  # less than one second gives a message
    _wait(lambda: window._session is not None)
    window.toggle_test()
    window.toggle_test()
    assert "too short" in window.result_text.text() and len(window.sound.played) == before + 1
    window.toggle_live()


def test_a_short_test_recording_gives_a_message(window):
    window.toggle_test()
    window.sound.recording = np.zeros(4800, np.float32)
    window.toggle_test()
    assert "too short" in window.status.text() and window._engine_job is None


def test_rename_and_delete_change_the_files(voices):
    assert library.rename_voice("anna", " Anna: Smith? ") == "Anna  Smith"
    assert library.free_name("ben") == "ben 2"
    with pytest.raises(ValueError):
        library.rename_voice("Anna  Smith", "ben")
    library.delete_voice("ben")
    assert [voice.name for voice in library.list_voices()] == ["Anna  Smith"]


def test_enroll_files_skips_a_file_that_is_not_audio_and_says_so_when_none_is(tmp_path):
    if not library.SPEAKER_MODEL.exists():
        pytest.skip("the speaker model is not there")
    bad = tmp_path / "notes.mp3"
    bad.write_text("not audio")
    with pytest.raises(ValueError, match="notes.mp3"):
        library.enroll_files([bad])


def _checks(window) -> list[bool]:
    return [window.voice_list.item(row).checkState() == Qt.CheckState.Checked for row in range(window.voice_list.count())]


def _click(window, row: int) -> None:
    window.voice_list._last_pick = ("", 0.0)  # not the second click of a double click
    window.voice_list.itemClicked.emit(window.voice_list.item(row))


def test_a_check_mark_starts_the_live_voice_and_no_check_mark_stops_it(window):
    assert _checks(window) == [False, False] and window.voice_name() == "anna"
    assert window.status.text() == app_module._IDLE_TEXT
    _click(window, 0)
    assert _checks(window) == [True, False]  # the box shows the mark while the engine starts
    _wait(lambda: window._session is not None)
    session = window._session
    _click(window, 1)  # a different voice gets the mark: the session continues
    assert _checks(window) == [False, True] and window.voice_name() == "ben" and window._session is session
    window.voice_list.itemClicked.emit(window.voice_list.item(1))  # the second click of a double click
    assert window._session is session
    _click(window, 1)
    assert _checks(window) == [False, False] and window._session is None and not session.running()
    assert window.voice_name() == "ben" and window.start_button.text() == "Start"
    window.toggle_live()  # the Start button gives the mark to the selected voice
    _wait(lambda: window._session is not None)
    assert _checks(window) == [False, True]


def test_no_session_stays_when_the_check_mark_goes_before_the_engine_is_ready(window):
    _click(window, 0)
    _click(window, 0)
    assert _checks(window) == [False, False]
    _wait(lambda: window._engine_job is None)
    assert window._session is None and not window.sound.sessions[0].running()
    assert window.sound.microphone_changes == 0


@pytest.fixture
def cable_window(qt, voices, tmp_path):
    sound = FakeSound()
    sound.cable = "cable"
    window = app_module.MainWindow(sound, QSettings(str(tmp_path / "cable.ini"), QSettings.Format.IniFormat))
    yield window
    window.close()


def test_with_the_cable_a_check_mark_makes_the_voice_the_microphone_of_windows(cable_window):
    window, sound = cable_window, cable_window.sound
    assert window.output_box.currentData() == app_module._ALL_PROGRAMS and "default microphone" in window.output_note.text()
    assert [window.input_box.itemData(i) for i in range(window.input_box.count())] == ["", "Microphone"]
    _click(window, 0)
    _wait(lambda: window._session is not None)
    assert window.sound.sessions[0].devices == (3, 9)  # the real microphone, and the cable end that is not the 16-channel one
    assert sound.microphones == ["cable"] * 3 and window._settings.value("microphone_before") == "headset|headset|array"
    assert window.status.text().startswith("Live with the voice 'anna' in all programs.")
    if window.quality_box.count() > 1:  # a new session does not give Windows its microphone back for a moment
        first = window._session
        window.quality_box.setCurrentIndex(1)
        _wait(lambda: window._session is not None and window._session is not first)
        assert sound.microphones == ["cable"] * 3 and sound.microphone_changes == 1
    _click(window, 0)
    assert window._session is None and sound.microphones == ["headset", "headset", "array"]
    assert not window._settings.contains("microphone_before")
    window.output_box.setCurrentIndex(window.output_box.findData("Headphones"))  # the user wants to hear the voice
    _click(window, 0)
    _wait(lambda: window._session is not None)
    assert window.sound.sessions[-1].devices == (3, 5) and sound.microphones == ["headset", "headset", "array"]
    assert window.status.text().startswith("Live with the voice 'anna'. ")


def test_the_window_gives_windows_its_microphone_back_when_it_closes_and_after_a_crash(qt, voices, tmp_path):
    settings = QSettings(str(tmp_path / "crash.ini"), QSettings.Format.IniFormat)
    sound = FakeSound()
    sound.cable = "cable"
    window = app_module.MainWindow(sound, settings)
    _click(window, 0)
    _wait(lambda: window._session is not None)
    assert sound.microphones == ["cable"] * 3
    window.close()
    assert sound.microphones == ["headset", "headset", "array"]

    settings.setValue("microphone_before", "headset|headset|array")  # a window that did not close left this
    sound = FakeSound()
    sound.cable, sound.microphones = "cable", ["cable"] * 3
    window = app_module.MainWindow(sound, settings)
    try:
        assert sound.microphones == ["headset", "headset", "array"] and not settings.contains("microphone_before")
    finally:
        window.close()


def test_a_long_list_scrolls_and_shows_the_voice_with_the_check_mark(qt, voices, tmp_path):
    for number in range(10):
        Voice(np.ones(256, np.float32), 60.0, 8, 0.9, 60.0).save(voices / f"voice {number}.npz")
    settings = QSettings(str(tmp_path / "long.ini"), QSettings.Format.IniFormat)
    settings.setValue("voice", "voice 8")
    window = app_module.MainWindow(FakeSound(), settings)
    try:
        window.show()  # off-screen
        QApplication.processEvents()
        voice_list = window.voice_list
        assert voice_list.count() == 12 and voice_list.height() < 6 * voice_list.sizeHintForRow(0)
        assert voice_list.verticalScrollBar().maximum() > 0
        checked = voice_list.item(voice_list.names().index("voice 8"))
        assert voice_list.viewport().rect().contains(voice_list.visualItemRect(checked))
    finally:
        window.close()


def test_rename_and_delete_move_the_trained_decoder(voices):
    folder = library.trained_path("anna") / "clear"
    folder.mkdir(parents=True)
    (folder / "gtm.onnx").write_bytes(b"x")
    assert library.load_voice("anna").trained == library.trained_path("anna")
    assert library.load_voice("ben").trained is None
    library.rename_voice("anna", "carl")
    assert (library.trained_path("carl") / "clear" / "gtm.onnx").exists() and not library.trained_path("anna").exists()
    library.delete_voice("carl")
    assert not library.trained_path("carl").exists()


def test_a_voice_uses_its_trained_decoder_only_when_the_variant_has_the_two_files(voices):
    class Target:
        meta = {"variant": "clear"}
        content_key = "none"

        def set_voice(self, *arguments, **options):
            self.decoder = options["decoder"]

    folder = library.trained_path("anna") / "clear"
    folder.mkdir(parents=True)
    (folder / "gtm.onnx").write_bytes(b"x")
    target = Target()
    library.use_voice(target, library.load_voice("anna"))
    assert target.decoder is None
    (folder / "dit.int8.onnx").write_bytes(b"x")
    library.use_voice(target, library.load_voice("anna"))
    assert target.decoder == folder


class _FakeTool:
    def __init__(self, lines: list[str], code: int) -> None:
        self.stdout, self._code = iter(lines), code

    def wait(self) -> int:
        return self._code


def test_train_voice_runs_the_tool_and_reports_the_steps(voices, monkeypatch):
    commands, seen = [], []
    lines = ["The tool reads the recordings and removes their noise.\n", "WARNING:root:a note\n",
             "The other voices speak the recordings: 3 of 6.\n", "step 20 of 40, 22 s\n", "The tool writes the decoder.\n"]
    monkeypatch.setattr(library.shutil, "which", lambda program: "uv.exe")
    monkeypatch.setattr(library.subprocess, "Popen", lambda command, **options: commands.append(command) or _FakeTool(lines, 0))
    assert library.train_voice("anna", "clear", lambda part, text: seen.append((round(part, 2), text))) == "anna (trained)"
    assert commands[0][:2] == ["uv.exe", "run"] and commands[0][-3:] == ["anna", "--variant", "clear"]
    library.train_voice("anna", "clear", beside_live=True)
    assert commands[1][-4:] == ["anna", "--variant", "clear", "--live"]
    assert seen == [(0.0, lines[0].strip()), (0.15, "The engine speaks the recordings in other voices"),
                    (0.6, "Training: step 20 of 40"), (0.6, "The tool writes the decoder.")]
    monkeypatch.setattr(library.subprocess, "Popen", lambda command, **options: _FakeTool(["The recordings of this voice are not there.\n"], 1))
    with pytest.raises(ValueError, match="are not there"):
        library.train_voice("anna", "clear")
    stops, released = [], threading.Event()

    class Tool:
        pid = 4242

        def __init__(self) -> None:
            self.stdout = self.lines()

        def lines(self):
            yield "step 10 of 40, 5 s\n"
            released.wait(10)

        def terminate(self) -> None:
            stops.append(["terminate"])

    monkeypatch.setattr(library.subprocess, "Popen", lambda command, **options: Tool())
    monkeypatch.setattr(library.subprocess, "run", lambda command, **options: stops.append(command))
    seen.clear()
    with pytest.raises(library.Cancelled):  # the tool gives no more lines, and the cancel command stops it
        library.train_voice("anna", "clear", lambda part, text: seen.append(text), lambda: bool(seen))
    released.set()
    assert len(stops) == 1 and (stops[0] == ["terminate"] or stops[0][:3] == ["taskkill", "/pid", "4242"])
    monkeypatch.setattr(library.shutil, "which", lambda program: None)
    with pytest.raises(ValueError, match="uv"):
        library.train_voice("anna", "clear")


def test_a_new_voice_gets_a_trained_copy_when_the_menu_item_is_on(window, tmp_path, monkeypatch):
    clip = tmp_path / "carl.mp3"
    clip.write_bytes(b"x")
    trained = []

    def enroll(files, progress=None, cancelled=None, **options):
        return library.Enrollment(Voice(np.ones(256, np.float32), 61.0, 8, 0.91, 61.0, sources=[str(f) for f in files]), 1, [], 1.0)

    def train(name, variant, progress=None, cancelled=None, beside_live=False):
        trained.append((name, variant, beside_live))
        library.shutil.copy2(library.profile_path(name), library.profile_path(library.trained_name(name)))
        (library.trained_path(library.trained_name(name)) / variant).mkdir(parents=True)
        return library.trained_name(name)

    monkeypatch.setattr(library, "enroll_files", enroll)
    monkeypatch.setattr(library, "train_voice", train)
    monkeypatch.setattr(library, "can_train", lambda: True)
    assert window.auto_train_action.isChecked()
    window.auto_train_action.setChecked(False)
    assert window._settings.value("auto_train") == ""
    window.add_voice([clip])
    _wait(lambda: window._enroll_job is None)
    assert window.voice_name() == "carl" and not trained
    window.auto_train_action.setChecked(True)
    assert window._settings.value("auto_train") == "1"
    clip2 = tmp_path / "dora.mp3"
    clip2.write_bytes(b"x")
    window.add_voice([clip2])
    _wait(lambda: trained and window._enroll_job is None)
    assert trained == [("dora", window.variant(), True)] and window.voice_name() == "dora (trained)"
    assert "dora (trained)" in window.enroll_text.text() and "More speech" in window.enroll_text.text()

    def fail(name, variant, progress=None, cancelled=None, beside_live=False):
        raise ValueError("The training needs the program uv.")

    monkeypatch.setattr(library, "train_voice", fail)
    clip4 = tmp_path / "finn.mp3"
    clip4.write_bytes(b"x")
    window.add_voice([clip4])
    _wait(lambda: window._enroll_job is None and "no trained copy" in window.enroll_text.text())
    assert window.voice_name() == "finn" and "program uv" in window.enroll_text.text()
    monkeypatch.setattr(library, "can_train", lambda: False)
    clip3 = tmp_path / "eve.mp3"
    clip3.write_bytes(b"x")
    window.add_voice([clip3])
    _wait(lambda: window._enroll_job is None and window.voice_name() == "eve")
    assert len(trained) == 1


def test_a_new_voice_stops_an_automatic_training(window, tmp_path, monkeypatch):
    started, stopped = [], []

    def enroll(files, progress=None, cancelled=None, **options):
        return library.Enrollment(Voice(np.ones(256, np.float32), 61.0, 8, 0.91, 61.0, sources=[str(f) for f in files]), 1, [], 1.0)

    def train(name, variant, progress=None, cancelled=None, beside_live=False):
        started.append(name)
        if name == "carl":
            while not cancelled():
                time.sleep(0.01)
            stopped.append(name)
            raise library.Cancelled
        library.shutil.copy2(library.profile_path(name), library.profile_path(library.trained_name(name)))
        (library.trained_path(library.trained_name(name)) / variant).mkdir(parents=True)
        return library.trained_name(name)

    monkeypatch.setattr(library, "enroll_files", enroll)
    monkeypatch.setattr(library, "train_voice", train)
    monkeypatch.setattr(library, "can_train", lambda: True)
    for name in ("carl", "dora"):
        (tmp_path / f"{name}.mp3").write_bytes(b"x")
    window.add_voice([tmp_path / "carl.mp3"])
    _wait(lambda: started == ["carl"])
    assert window.voice_name() == "carl"
    window.add_voice([tmp_path / "dora.mp3"])
    assert "stops the training" in window.enroll_text.text()
    _wait(lambda: window.voice_name() == "dora (trained)" and window._enroll_job is None)
    assert started == ["carl", "dora"] and stopped == ["carl"]
    assert not library.profile_path("carl (trained)").exists()


def test_the_menu_makes_a_trained_copy_and_selects_it(window, monkeypatch):
    def train(name, variant, progress=None, cancelled=None, beside_live=False):
        progress(0.5, "Training: step 20 of 40")
        library.shutil.copy2(library.profile_path(name), library.profile_path(library.trained_name(name)))
        (library.trained_path(library.trained_name(name)) / variant).mkdir(parents=True)
        return library.trained_name(name)

    monkeypatch.setattr(library, "train_voice", train)
    monkeypatch.setattr(app_module.QMessageBox, "question", lambda *arguments: app_module.QMessageBox.StandardButton.Yes)
    shown = []
    monkeypatch.setattr(app_module.QMessageBox, "information", lambda parent, title, text: shown.append(text))
    window.train_action.trigger()
    _wait(lambda: window._enroll_job is None)
    assert window.voice_name() == "anna (trained)" and "ready" in window.enroll_text.text()
    window.train_action.trigger()
    assert shown == ["The voice 'anna (trained)' is a trained copy."] and window._enroll_job is None


def test_enroll_files_gives_a_first_profile_and_then_closer_ones(tmp_path, monkeypatch):
    import soundfile as sf

    from voice_engine.enroll import SpeakerEncoder

    class Encoder(SpeakerEncoder):
        equalize_amount = 0.0

        def __init__(self) -> None:
            pass

        def embed(self, samples: np.ndarray) -> np.ndarray:
            return np.ones(256, np.float32)

    monkeypatch.setattr(library, "speaker_encoder", Encoder)
    monkeypatch.setattr(library, "installed_variants", lambda: [])
    file = tmp_path / "talk.wav"
    sf.write(file, (np.random.default_rng(0).standard_normal(16000 * 40) * 0.1).astype(np.float32), 16000)
    seen = []
    result = library.enroll_files([file], on_voice=lambda voice: seen.append((voice.segments, voice.seconds_used, voice.sources)))
    assert seen[0][:2] == (2, 8.0) and seen[1][0] == 3 and result.voice.segments > 3
    assert all(sources == [str(file)] for _, _, sources in seen) and result.voice.sources == [str(file)]
    assert library.enroll_files([file]).voice.segments == result.voice.segments  # the same profile with no early profiles


def test_a_new_voice_is_usable_before_the_engine_has_heard_all_the_speech(window, tmp_path, monkeypatch):
    go = threading.Event()
    calls = []

    def enroll(files, progress=None, cancelled=None, on_voice=None, first_variant=""):
        sources = [str(file) for file in files]
        calls.append((on_voice is not None, first_variant))
        if on_voice is None:
            return library.Enrollment(Voice(np.ones(256, np.float32), 130.0, 16, 0.9, 130.0, sources=sources), 2, [], 1.0)
        on_voice(Voice(np.ones(256, np.float32), 5.0, 1, 1.0, 18.0, sources=sources))
        progress(0.3, "Recording 1 of 1")
        go.wait(20)
        if cancelled():
            raise library.Cancelled
        on_voice(Voice(np.ones(256, np.float32), 24.0, 3, 0.9, 24.0, sources=sources))
        return library.Enrollment(Voice(np.ones(256, np.float32), 61.0, 8, 0.91, 61.0, sources=sources), 1, [], 1.0)

    def add(name: str) -> None:
        clip = tmp_path / f"{name}.mp3"
        clip.write_bytes(b"x")
        go.clear()
        window.add_voice([clip])
        _wait(lambda: window.voice_name() == name and window.enroll_bar.value() == 300)

    monkeypatch.setattr(library, "enroll_files", enroll)
    add("gina")  # the voice is in the list and selected while the work continues
    assert window._enroll_job is not None and library.load_voice("gina").segments == 1
    assert "You can use the voice 'gina' now" in window.enroll_text.text() and window.start_button.isEnabled()
    assert calls == [(True, window.variant())]
    go.set()
    _wait(lambda: window._enroll_job is None)
    assert library.load_voice("gina").segments == 8 and window.voice_name() == "gina"
    assert "The voice 'gina' is ready" in window.enroll_text.text()

    add("hugo")  # a person who selects a different voice during the work keeps that voice
    window.voice_list.select("anna")
    assert window.voice_name() == "anna"
    go.set()
    _wait(lambda: window._enroll_job is None)
    assert window.voice_name() == "anna" and library.load_voice("hugo").segments == 8

    add("ivan")  # Cancel removes the voice
    window._enroll_job.cancel()
    go.set()
    _wait(lambda: window._enroll_job is None)
    assert "ivan" not in window.voice_list.names() and not library.profile_path("ivan").exists()
    assert window.enroll_text.text() == "Stopped."

    (tmp_path / "ben.mp3").write_bytes(b"x")  # more recordings for a voice: its profile changes only at the end
    more = tmp_path / "ben2.mp3"
    more.write_bytes(b"x")
    window.add_voice([more], into="ben")
    _wait(lambda: window._enroll_job is None)
    assert calls[-1][0] is False and library.load_voice("ben").segments == 16
