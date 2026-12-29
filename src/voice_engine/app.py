"""The window: drop recordings of a voice, select the devices, press Start.

Start it with `voice-app`, or drop audio files on its shortcut. The window and the command
line use the same engine and the same voice profiles (`library.py`).
"""
from __future__ import annotations

import json
import math
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path

import numpy as np
from PySide6.QtCore import QObject, QSettings, Qt, QTimer, Signal
from PySide6.QtGui import QAction, QIcon, QKeySequence, QShortcut
from PySide6.QtNetwork import QLocalServer, QLocalSocket
from PySide6.QtWidgets import (QAbstractItemView, QApplication, QCheckBox, QComboBox, QFileDialog, QFormLayout, QFrame, QGroupBox,
                               QHBoxLayout, QInputDialog, QLabel, QListWidget, QListWidgetItem, QMenu, QMessageBox,
                               QProgressBar, QPushButton, QToolButton, QVBoxLayout, QWidget)

from . import library
from .library import VOICES
from .system_audio import CABLE_MARK

APP_NAME = "Voice Engine"
_SERVER_NAME = "voice-engine-app"
_ICON = Path(__file__).with_name("app.ico")
_LOG = VOICES / ".app.log"
_DEVICE_RATE = 48000
_ENGINE_RATE = 16000
_TEST_SECONDS = 30  # the longest test recording
_METER_FLOOR_DB = 60.0
_ALL_PROGRAMS = "@all"  # the output that makes the voice the default microphone of Windows
_IDLE_TEXT = "Put a check mark on a voice to speak with that voice."
_EARLY_TEXT = "You can use the voice '{name}' now. The engine listens to all the speech to make the voice closer."
_ENCODER_KEEP_MS = 20000  # the speaker encoder stays in the memory for this time after files came near the window
_QUALITY = {  # the text for each variant; the delay figures are from README.md
    "fast": "Fastest: 0.14 s delay",
    "balanced": "Balanced: 0.18 s delay",
    "rich": "Closer voice: 0.22 s delay",
    "clear": "Clearest words: 0.35 s delay",
}
_SPEAKER_WORDS = ("speaker", "lautsprecher", "haut-parleur", "altavoces")
_STYLE = """
#drop { border: 1px dashed palette(mid); border-radius: 6px; }
#drop[active="true"] { border: 2px solid palette(highlight); }
#hint { color: palette(placeholder-text); }
#more::menu-indicator { image: none; }
#primary { background: palette(highlight); color: palette(highlighted-text); border: none; border-radius: 4px; font-weight: 600; }
#primary:hover { background: palette(accent); }
#primary:pressed { background: palette(dark); }
#primary:disabled { background: palette(midlight); color: palette(placeholder-text); }
"""


class Job(QObject):
    """One piece of work in a thread of its own. The signals arrive in the thread of the window."""

    progress = Signal(float, str)
    early = Signal(str)  # the name of a new voice that is usable before the work is complete
    done = Signal(object)
    failed = Signal(str)
    stopped = Signal()

    def __init__(self, work, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._work = work
        self.kind = ""
        self._cancel = threading.Event()
        self._thread = threading.Thread(target=self._run, name="voice-job", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def cancel(self) -> None:
        self._cancel.set()

    def cancelled(self) -> bool:
        return self._cancel.is_set()

    def wait(self, seconds: float) -> None:
        self._thread.join(seconds)

    def _run(self) -> None:
        try:
            result = self._work(self)
        except library.Cancelled:
            self.stopped.emit()
        except (ValueError, RuntimeError, OSError) as failure:
            self.failed.emit(str(failure))
        except Exception:
            _log(traceback.format_exc())
            self.failed.emit(f"The work stopped on an error. The details are in {_LOG}.")
        else:
            self.done.emit(result)


class DropFrame(QFrame):
    """A frame that accepts files and folders from the Explorer."""

    dropped = Signal(list)
    entered = Signal()  # the pointer came onto the frame with files

    def __init__(self) -> None:
        super().__init__()
        self.setObjectName("drop")
        self.setAcceptDrops(True)

    def set_active(self, active: bool) -> None:
        self.setProperty("active", active)
        self.style().unpolish(self)
        self.style().polish(self)

    def dragEnterEvent(self, event) -> None:
        if _local_paths(event.mimeData()):
            self.set_active(True)
            self.entered.emit()
            event.acceptProposedAction()

    def dragLeaveEvent(self, event) -> None:
        self.set_active(False)

    def dropEvent(self, event) -> None:
        self.set_active(False)
        paths = _local_paths(event.mimeData())
        if paths:
            event.acceptProposedAction()
            self.dropped.emit(paths)


class VoiceList(QListWidget):
    """The voices, each with a check box. One voice is selected. It has the check mark while the live voice is on."""

    chosen = Signal(str)  # a different voice is selected
    switched = Signal(bool)  # the user wants the live voice on or off
    _ROWS = 5  # more voices than this scroll
    _SECOND_CLICK = 0.4  # seconds: the second click of a double click does nothing

    def __init__(self) -> None:
        super().__init__()
        self._selected = ""
        self._live = False
        self._last_pick = ("", 0.0)
        self.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setAccessibleName("Voices")
        self.itemClicked.connect(self.pick)  # a click on the name does the same as a click on the box

    def fill(self, voices: list[tuple[str, str]], selected: str) -> None:
        """Show `voices` as (name, text). `selected` is the selected voice, or the first voice when it is not there."""
        self.blockSignals(True)
        self.clear()
        for name, text in voices:
            item = QListWidgetItem(text)
            item.setData(Qt.ItemDataRole.UserRole, name)
            item.setFlags(Qt.ItemFlag.ItemIsEnabled)  # the box shows the state of the engine: pick() changes it
            self.addItem(item)
        names = self.names()
        self._selected = selected if selected in names else (names[0] if names else "")
        self._show()
        self.blockSignals(False)
        if names:
            self.setFixedHeight(min(len(names), self._ROWS) * self.sizeHintForRow(0) + 2 * self.frameWidth())
            # In a long list, the selected voice must be in view.
            self.scrollToItem(self.item(names.index(self._selected)), QAbstractItemView.ScrollHint.PositionAtCenter)
        self.setVisible(bool(names))

    def names(self) -> list[str]:
        return [self.item(row).data(Qt.ItemDataRole.UserRole) for row in range(self.count())]

    def selected(self) -> str:
        return self._selected

    def checked(self) -> str:
        """The voice with the check mark, or "" when the live voice is off."""
        return self._selected if self._live else ""

    def select(self, name: str) -> None:
        changed = name != self._selected and name in self.names()
        if changed:
            self._selected = name
            self._show()
            self.chosen.emit(name)

    def set_live(self, live: bool) -> None:
        """Show the check mark on the selected voice, or on no voice."""
        if live != self._live:
            self._live = live
            self._show()

    def pick(self, item: QListWidgetItem) -> None:
        """The user clicked a voice: a different voice gets the check mark, and the voice with the check mark loses it."""
        name = item.data(Qt.ItemDataRole.UserRole)
        now = time.monotonic()
        if self._last_pick[0] == name and now - self._last_pick[1] < self._SECOND_CLICK:
            return
        self._last_pick = (name, now)
        if name != self._selected:
            self.select(name)
            if not self._live:
                self.switched.emit(True)
        else:
            self.switched.emit(not self._live)

    def keyPressEvent(self, event) -> None:
        if event.key() in (Qt.Key.Key_Space, Qt.Key.Key_Return, Qt.Key.Key_Enter) and self.currentItem() is not None:
            self.pick(self.currentItem())
        else:
            super().keyPressEvent(event)

    def _show(self) -> None:
        self.blockSignals(True)
        for row in range(self.count()):
            item = self.item(row)
            on = item.data(Qt.ItemDataRole.UserRole) == self._selected
            item.setCheckState(Qt.CheckState.Checked if on and self._live else Qt.CheckState.Unchecked)
            font = item.font()
            font.setBold(on)
            item.setFont(font)
        self.blockSignals(False)


class DeviceBox(QComboBox):
    """A list of devices that reads the devices of Windows again when it opens."""

    about_to_open = Signal()

    def showPopup(self) -> None:
        self.about_to_open.emit()
        super().showPopup()


class Sound:
    """The sound card work of the window that is not the live session. A test puts a stand-in here."""

    def __init__(self) -> None:
        self._recorder = None
        self._blocks: list[np.ndarray] = []
        self._peak = 0.0

    def open_session(self, converter, input_device, output_device):
        """A live session that runs."""
        import sounddevice as sd

        from .live import LiveSession

        session = LiveSession(converter, input_device, output_device, exclusive_input=True)
        try:
            session.start()
        except sd.PortAudioError as failure:
            session.stop()
            raise RuntimeError(f"Cannot start the sound devices: {failure}") from failure
        return session

    def devices(self) -> tuple[list[tuple[int, str, str, str]], tuple[int | None, int | None]]:
        from .live import default_wasapi_devices, list_devices

        return list_devices(), default_wasapi_devices()

    def cable_microphone(self) -> str:
        """The Windows id of the microphone end of the virtual cable, or "" when there is no cable."""
        from . import system_audio

        return system_audio.cable_microphone()

    def default_microphones(self) -> list[str]:
        from . import system_audio

        return system_audio.default_microphones()

    def set_default_microphones(self, endpoints: list[str]) -> None:
        from . import system_audio

        system_audio.set_default_microphones(endpoints)

    def refresh(self) -> None:
        from .live import refresh_devices

        refresh_devices()

    def record(self, device: int | None) -> None:
        import sounddevice as sd

        self._blocks, self._peak, error = [], 0.0, None
        for channels in (1, 2):
            try:
                self._recorder = sd.InputStream(device=device, channels=channels, samplerate=_DEVICE_RATE, dtype="float32",
                                                callback=self._on_block, extra_settings=_auto_convert())
                break
            except sd.PortAudioError as failure:
                error = failure
        else:
            raise RuntimeError(f"Cannot open the microphone: {error}")
        self._recorder.start()

    def _on_block(self, indata, frames, time_info, status) -> None:
        block = indata[:, 0].copy()
        self._blocks.append(block)
        self._peak = max(self._peak, float(np.abs(block).max(initial=0.0)))

    def record_level(self) -> float:
        peak, self._peak = self._peak, 0.0
        return peak

    def record_stop(self) -> np.ndarray:
        """Stop the recording. Return its samples at 48 kHz."""
        if self._recorder is not None:
            self._recorder.close()
            self._recorder = None
        return np.concatenate(self._blocks) if self._blocks else np.zeros(0, np.float32)

    def play(self, samples: np.ndarray, rate: int, device: int | None) -> None:
        import sounddevice as sd

        sd.play(samples, rate, device=device, extra_settings=_auto_convert())

    def play_stop(self) -> None:
        import sounddevice as sd

        sd.stop()

    def playing(self) -> bool:
        import sounddevice as sd

        try:
            return bool(sd.get_stream().active)
        except RuntimeError:  # nothing played yet
            return False


class MainWindow(QWidget):
    def __init__(self, sound: Sound | None = None, settings: QSettings | None = None) -> None:
        super().__init__()
        self.sound = sound or Sound()
        self._settings = settings or QSettings(str(VOICES / ".app.ini"), QSettings.Format.IniFormat)
        self._enroll_job: Job | None = None  # makes a voice profile
        self._early_voice = ""  # the new voice that is usable while its enroll job continues
        self._auto_training = False  # the enroll job is a training that the window started
        self._waiting_voice: tuple[list[Path], str] | None = None  # the voice to make when that training stops
        self._encoder_timer = QTimer(self)  # releases the speaker encoder when no new voice came
        self._encoder_timer.setSingleShot(True)
        self._encoder_timer.timeout.connect(self._release_encoder)
        self._engine_job: Job | None = None  # uses the converter: starts the live session, or converts a test or a file
        self._session = None
        self._converter = None  # the converter of the live session
        self._cache: tuple[str, object] | None = None  # (variant, converter): one converter stays ready
        self._recording_since: float | None = None
        self._live_test_since: float | None = None  # the live session keeps its output for a test since this time
        self._result: tuple[np.ndarray, int] | None = None  # (samples, rate) for the Play button
        self._result_file: Path | None = None
        self._meter_values = [0.0, 0.0]
        self._last_stats = 0.0
        self._restart_wanted = False
        self._stop_wanted = False  # the user removed the check mark before the session was there
        self._live_figures: dict = {}  # of the live session, for the log
        self._route_failed = False

        self.setWindowTitle(APP_NAME)
        if _ICON.exists():
            self.setWindowIcon(QIcon(str(_ICON)))
        self.setAcceptDrops(True)
        self.setStyleSheet(_STYLE)
        self._build()
        self._timer = QTimer(self)
        self._timer.setInterval(60)
        self._timer.timeout.connect(self._tick)
        self._timer.start()
        QShortcut(QKeySequence(Qt.Key.Key_Escape), self, activated=self._escape)

        self._set_route(False)  # after a crash, Windows gets its microphone back
        self._fill_devices()
        self._fill_quality()
        self._fill_voices(self._settings.value("voice", ""))
        geometry = self._settings.value("geometry")
        if geometry is not None:
            self.restoreGeometry(geometry)
        self._update()

    # ---------------------------------------------------------------- layout

    def _build(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(16, 16, 16, 12)
        root.setSpacing(12)

        voice_group = QGroupBox("1. Voice")
        box = QVBoxLayout(voice_group)
        self.voice_list = VoiceList()
        self.voice_list.chosen.connect(self._voice_selected)
        self.voice_list.switched.connect(self._switch_live)
        box.addWidget(self.voice_list)
        row = QHBoxLayout()
        self.voice_info = QLabel()
        self.voice_info.setObjectName("hint")
        self.voice_info.setWordWrap(True)
        row.addWidget(self.voice_info, 1)
        self.voice_menu_button = QToolButton()
        self.voice_menu_button.setObjectName("more")
        self.voice_menu_button.setText("⋯")
        self.voice_menu_button.setToolTip("More for the voice in bold")
        self.voice_menu_button.setAccessibleName("More for the voice in bold")
        self.voice_menu_button.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        menu = QMenu(self)
        self.add_action = QAction("Add recordings to this voice…", self, triggered=self._browse_more)
        self.train_action = QAction("Make a trained copy…", self, triggered=self._train)
        self.auto_train_action = QAction("Train each new voice", self, checkable=True)
        self.auto_train_action.setChecked(bool(self._settings.value("auto_train", "1")))
        self.auto_train_action.toggled.connect(lambda checked: self._settings.setValue("auto_train", "1" if checked else ""))
        self.rename_action = QAction("Rename…", self, triggered=self._rename)
        self.delete_action = QAction("Delete", self, triggered=self._delete)
        menu.addActions([self.add_action, self.train_action, self.rename_action, self.delete_action])
        menu.addSeparator()
        menu.addAction(self.auto_train_action)
        menu.addSeparator()
        menu.addAction(QAction("Open the folder of the voices", self, triggered=lambda: _open_folder(VOICES)))
        self.voice_menu_button.setMenu(menu)
        row.addWidget(self.voice_menu_button)
        box.addLayout(row)

        self.voice_drop = DropFrame()
        self.voice_drop.dropped.connect(self.add_voice)
        self.voice_drop.entered.connect(self._want_encoder)
        drop = QVBoxLayout(self.voice_drop)
        drop.setContentsMargins(12, 12, 12, 12)
        title = QLabel("Drop the recordings of one voice here")
        font = title.font()
        font.setBold(True)
        title.setFont(font)
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        drop.addWidget(title)
        hint = QLabel("Audio or video files of all types, or a folder. One minute of speech is sufficient. "
                      "More recordings give a closer voice.")
        hint.setObjectName("hint")
        hint.setWordWrap(True)
        hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        drop.addWidget(hint)
        self.browse_button = QPushButton("Browse…")
        self.browse_button.clicked.connect(self._browse_new)
        drop.addWidget(self.browse_button, 0, Qt.AlignmentFlag.AlignCenter)
        box.addWidget(self.voice_drop)

        self.enroll_row = QWidget()
        row = QHBoxLayout(self.enroll_row)
        row.setContentsMargins(0, 0, 0, 0)
        self.enroll_bar = QProgressBar()
        self.enroll_bar.setRange(0, 1000)
        self.enroll_bar.setTextVisible(False)
        row.addWidget(self.enroll_bar, 1)
        self.enroll_cancel = QPushButton("Cancel")
        self.enroll_cancel.clicked.connect(lambda: self._enroll_job and self._enroll_job.cancel())
        row.addWidget(self.enroll_cancel)
        box.addWidget(self.enroll_row)
        self.enroll_text = QLabel()
        self.enroll_text.setWordWrap(True)
        box.addWidget(self.enroll_text)
        root.addWidget(voice_group)

        speak_group = QGroupBox("2. Speak")
        box = QVBoxLayout(speak_group)
        form = QFormLayout()
        self.input_box, self.output_box, self.quality_box = DeviceBox(), DeviceBox(), QComboBox()
        for device_box in (self.input_box, self.output_box, self.quality_box):
            # The width of the window does not follow the longest device name.
            device_box.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
            device_box.setMinimumContentsLength(28)
        for device_box in (self.input_box, self.output_box):
            device_box.about_to_open.connect(self._refresh_devices)
            device_box.currentIndexChanged.connect(self._setting_changed)
        self.quality_box.currentIndexChanged.connect(self._setting_changed)
        form.addRow("Microphone", self.input_box)
        form.addRow("Output", self.output_box)
        form.addRow("Quality", self.quality_box)
        self.echo_check = QCheckBox("Remove the echo of the room")
        self.echo_check.setToolTip("For a microphone that is far from your mouth, such as the microphone of a laptop.\n"
                                   "The words become clearer. The delay increases by 0.02 s.")
        self.echo_check.setChecked(bool(self._settings.value("echo_filter", "")))
        self._echo_wanted = self.echo_check.isChecked()
        self.echo_check.toggled.connect(self._setting_changed)
        form.addRow("", self.echo_check)
        box.addLayout(form)
        self.output_note = QLabel()
        self.output_note.setObjectName("hint")
        self.output_note.setWordWrap(True)
        box.addWidget(self.output_note)
        row = QHBoxLayout()
        self.start_button = QPushButton("Start")
        self.start_button.setObjectName("primary")
        self.start_button.setDefault(True)
        self.start_button.setMinimumHeight(36)
        self.start_button.clicked.connect(self.toggle_live)
        row.addWidget(self.start_button, 2)
        self.test_button = QPushButton("Record a test")
        self.test_button.setMinimumHeight(36)
        self.test_button.setToolTip("Record some seconds of your speech, then hear them in the voice. "
                                    "This is also possible without headphones.")
        self.test_button.clicked.connect(self.toggle_test)
        row.addWidget(self.test_button, 1)
        box.addLayout(row)
        meters = QFormLayout()
        self.meters = [QProgressBar(), QProgressBar()]
        for meter, name in zip(self.meters, ("Microphone level", "Voice level")):
            meter.setRange(0, int(_METER_FLOOR_DB))
            meter.setTextVisible(False)
            meter.setFixedHeight(6)
            meter.setAccessibleName(name)
            meters.addRow(name, meter)
        box.addLayout(meters)
        self.status = QLabel()
        self.status.setWordWrap(True)
        box.addWidget(self.status)
        root.addWidget(speak_group)

        convert_group = QGroupBox("3. Convert a recording")
        box = QVBoxLayout(convert_group)
        self.convert_drop = DropFrame()
        self.convert_drop.dropped.connect(lambda paths: self.convert_file(paths[0]))
        row = QHBoxLayout(self.convert_drop)
        row.setContentsMargins(12, 8, 8, 8)
        label = QLabel("Drop a recording of speech here. You get it in the voice in bold.")
        label.setWordWrap(True)
        row.addWidget(label, 1)
        self.convert_button = QPushButton("Choose a file…")
        self.convert_button.clicked.connect(self._browse_convert)
        row.addWidget(self.convert_button)
        box.addWidget(self.convert_drop)
        self.convert_row = QWidget()
        row = QHBoxLayout(self.convert_row)
        row.setContentsMargins(0, 0, 0, 0)
        self.convert_bar = QProgressBar()
        self.convert_bar.setRange(0, 1000)
        self.convert_bar.setTextVisible(False)
        row.addWidget(self.convert_bar, 1)
        self.convert_cancel = QPushButton("Cancel")
        self.convert_cancel.clicked.connect(lambda: self._engine_job and self._engine_job.cancel())
        row.addWidget(self.convert_cancel)
        box.addWidget(self.convert_row)
        self.result_row = QWidget()
        row = QHBoxLayout(self.result_row)
        row.setContentsMargins(0, 0, 0, 0)
        self.result_text = QLabel()
        self.result_text.setWordWrap(True)
        row.addWidget(self.result_text, 1)
        self.play_button = QPushButton("Play")
        self.play_button.clicked.connect(self.toggle_play)
        row.addWidget(self.play_button)
        self.show_button = QPushButton("Show in folder")
        self.show_button.clicked.connect(lambda: self._result_file and _open_folder(self._result_file))
        row.addWidget(self.show_button)
        box.addWidget(self.result_row)
        root.addWidget(convert_group)

        self.calls_link = QLabel('<a href="#">Use the voice in calls and in other programs</a>')
        self.calls_link.linkActivated.connect(self._explain_calls)
        root.addWidget(self.calls_link)
        root.addStretch(1)
        self.setMinimumWidth(440)

    # ---------------------------------------------------------------- lists

    def _fill_voices(self, select: str = "") -> None:
        select = select or self.voice_name()
        self.voices = library.list_voices()
        self.voice_list.fill([(voice.name, f"{voice.name}   ·   {_spoken(voice.seconds)}") for voice in self.voices], select)
        self._voice_selected()

    def _fill_quality(self) -> None:
        self.quality_box.blockSignals(True)
        for variant in library.installed_variants():
            self.quality_box.addItem(_QUALITY[variant], variant)
        index = self.quality_box.findData(self._settings.value("variant", "fast"))
        self.quality_box.setCurrentIndex(max(0, index))
        self.quality_box.blockSignals(False)

    def _fill_devices(self) -> None:
        try:
            devices, defaults = self.sound.devices()
        except Exception as failure:  # no sound system: the lists stay empty and Start gives the reason
            _log(repr(failure))
            devices, defaults = [], (None, None)
        try:
            has_cable = self._cable_output(devices) is not None and bool(self.sound.cable_microphone())
        except OSError as failure:
            _log(repr(failure))
            has_cable = False
        for device_box, direction, default, key in ((self.input_box, "input", defaults[0], "input"),
                                                    (self.output_box, "output", defaults[1], "output")):
            wanted = device_box.currentData() if device_box.count() else self._settings.value(key, "")
            if direction == "output" and not device_box.count() and not wanted and not self._settings.contains("output_chosen"):
                wanted = _ALL_PROGRAMS  # until the user selects a different output
            device_box.blockSignals(True)
            device_box.clear()
            names = {index: name for index, kind, name, _ in devices if kind == direction}
            if direction == "input":  # the microphone end of the cable has the voice of the engine, not the user
                names = {index: name for index, name in names.items() if CABLE_MARK not in name}
            elif has_cable:
                device_box.addItem("All programs (the voice is your microphone)", _ALL_PROGRAMS)
            if default in names:
                device_box.addItem(f"Default: {names[default]}", "")
            for name in names.values():
                device_box.addItem(name, name)
            device_box.setCurrentIndex(max(0, device_box.findData(wanted or "")))
            device_box.setToolTip(device_box.currentText())  # the list can cut a long name
            device_box.blockSignals(False)
        self._devices, self._defaults = devices, defaults
        self._output_changed()

    def _refresh_devices(self) -> None:
        if self._session is None and self._recording_since is None and not self.sound.playing():
            try:
                self.sound.refresh()
            except Exception as failure:
                _log(repr(failure))
            self._fill_devices()

    @staticmethod
    def _cable_output(devices) -> tuple[int, str] | None:
        """(index, name) of the end of the virtual cable that the engine plays into."""
        ends = [(index, name) for index, kind, name, _ in devices if kind == "output" and CABLE_MARK in name]
        return next((end for end in ends if end[1].lower().startswith("cable input")), ends[0] if ends else None)

    def _all_programs(self) -> bool:
        return self.output_box.currentData() == _ALL_PROGRAMS

    def _listen_device(self) -> int | None:
        """The device for sound that the user hears: the cable is for other programs."""
        return self._defaults[1] if self._all_programs() else self._device(self.output_box, "output")[0]

    def _device(self, device_box: QComboBox, direction: str) -> tuple[int | None, str]:
        """(index, name) of the device that the list shows."""
        name = device_box.currentData()
        if name == _ALL_PROGRAMS:
            cable = self._cable_output(self._devices)
            if cable is None:
                raise ValueError("The virtual cable is not connected.")
            return cable
        if not name:
            default = self._defaults[0 if direction == "input" else 1]
            names = {index: label for index, kind, label, _ in self._devices if kind == direction}
            return default, names.get(default, "")
        for index, kind, label, _ in self._devices:
            if kind == direction and label == name:
                return index, label
        raise ValueError(f"The device '{name}' is not connected.")

    def voice_name(self) -> str:
        """The selected voice. It has the check mark while the live voice is on."""
        return self.voice_list.selected()

    def variant(self) -> str:
        return self.quality_box.currentData() or "fast"

    # ---------------------------------------------------------------- voices

    def dragEnterEvent(self, event) -> None:
        if _local_paths(event.mimeData()):
            self.voice_drop.set_active(True)
            self._want_encoder()
            event.acceptProposedAction()

    def dragLeaveEvent(self, event) -> None:
        self.voice_drop.set_active(False)

    def _want_encoder(self) -> None:
        """Recordings are possibly on their way: load the speaker encoder now, so that the voice is ready 1.3 seconds earlier."""
        library.preload_speaker_encoder()
        self._encoder_timer.start(_ENCODER_KEEP_MS)

    def _release_encoder(self) -> None:
        library.release_speaker_encoder()  # work that uses the encoder at this moment keeps it until its end

    def dropEvent(self, event) -> None:
        self.voice_drop.set_active(False)
        paths = _local_paths(event.mimeData())
        if paths:
            event.acceptProposedAction()
            self.add_voice(paths)

    def _browse_new(self) -> None:
        self._want_encoder()
        files, _ = QFileDialog.getOpenFileNames(self, "Recordings of one voice", self._last_folder(), _audio_filter())
        if files:
            self._settings.setValue("folder", str(Path(files[0]).parent))
            self.add_voice([Path(file) for file in files])

    def _browse_more(self) -> None:
        name = self.voice_name()
        self._want_encoder()
        files, _ = QFileDialog.getOpenFileNames(self, f"More recordings of {name}", self._last_folder(), _audio_filter())
        if files:
            self._settings.setValue("folder", str(Path(files[0]).parent))
            self.add_voice([Path(file) for file in files], into=name)

    def _last_folder(self) -> str:
        return self._settings.value("folder", str(Path.home()))

    def add_voice(self, paths: list[Path], into: str = "") -> None:
        """Make a voice from the files and folders in `paths`. With `into`, add them to that voice."""
        from .enroll import clip_files

        paths = [Path(path) for path in paths]
        if self._enroll_job is not None and self._auto_training:  # a new voice is more important than a trained copy
            self._waiting_voice = (paths, into)
            self._enroll_job.cancel()
            self._say_enroll("The engine stops the training and makes the new voice.")
            return
        if self._enroll_job is not None:
            self._say_enroll("Wait until the engine has made the voice that it makes now, or click Cancel.")
            return
        files = clip_files([path for path in paths if path.exists()])
        if not files:
            self._say_enroll("There are no audio files in what you gave.")
            return
        if into:
            known = next((voice.sources for voice in self.voices if voice.name == into), ())
            if not known:
                QMessageBox.information(self, APP_NAME, f"The voice '{into}' does not know its recordings. "
                                                        "Make a new voice from all the recordings together.")
                return
            earlier = [Path(source) for source in known if Path(source).exists()]
            files = earlier + [file for file in files if file not in earlier]
            name = into
        else:
            first = paths[0]
            name = library.free_name(first.name if first.is_dir() else first.stem)

        variant = self.variant()

        def work(job: Job):
            saved = False

            def early(voice) -> None:
                nonlocal saved
                voice.save(library.profile_path(name))
                saved = True
                job.early.emit(name)

            try:  # a voice that gets more recordings keeps its profile until the new one is complete
                result = library.enroll_files(files, job.progress.emit, job.cancelled, on_voice=None if into else early,
                                              first_variant=variant)
            except BaseException:
                if saved:
                    library.profile_path(name).unlink(missing_ok=True)  # no voice from a part of the work
                raise
            result.voice.save(library.profile_path(name))
            return name, result

        self.enroll_bar.setValue(0)
        self._early_voice = ""
        self._say_enroll(f"The engine listens to {_count(len(files), 'recording')}…")
        self._start_job("enroll", work, self._enrolled, self._enroll_failed, self._enroll_progress, self._voice_early)

    def _voice_early(self, name: str) -> None:
        """The enroll job has a first profile of the new voice, or a closer one. The voice is usable from this moment."""
        if not self._early_voice:
            self._early_voice = name
            self._fill_voices(name)  # also gives the voice to a live session
            self._say_enroll(_EARLY_TEXT.format(name=name))
            if self._session is None:
                self.start_button.setFocus()
        elif self.voice_name() == name:
            self._apply_voice()

    def _enroll_progress(self, part: float, text: str) -> None:
        self.enroll_bar.setValue(int(part * 1000))
        self.enroll_text.setText(_EARLY_TEXT.format(name=self._early_voice) if self._early_voice else text)

    def _enrolled(self, outcome) -> None:
        name, result = outcome
        voice = result.voice
        early, self._early_voice = self._early_voice, ""
        self._release_encoder_soon()
        hints = ""
        if result.skipped:
            hints += f" The engine cannot read {_count(len(result.skipped), 'file')}: {Path(result.skipped[0]).name}."
        if voice.seconds_other >= 1:
            hints += (f" The recordings have {_spoken(voice.seconds_other)} of a second person. "
                      "The voice is the person who speaks the most.")
        elif voice.consistency < 0.8:
            hints += " The recordings possibly contain a second voice or music, which makes the voice less accurate."
        elif voice.seconds_person < library.ENOUGH_SPEECH_SECONDS:
            hints += " More speech gives a closer voice. Recordings from different days help the most."
        self._say_enroll(f"The voice '{name}' is ready: {_spoken(voice.seconds_found)} of speech.{hints}")
        # A person who selected a different voice while the work continued keeps that voice.
        self._fill_voices(name if not early or self.voice_name() == name else "")
        self._apply_voice()
        if self._session is None:
            self.start_button.setFocus()
        # A trained copy is nearer to the recordings than the voice (README.md, "A trained copy of a voice").
        if (self.auto_train_action.isChecked() and library.can_train()
                and voice.seconds_person >= library.TRAIN_LEAST_SECONDS and not library.trained_path(name).exists()):
            self._start_training(name, self.variant(), f"The voice '{name}' is ready. The engine now trains a closer copy of it "
                                                       "(4 to 5 minutes). You can use the voice during this time.", hints, automatic=True)

    def _enroll_failed(self, text: str) -> None:
        self._release_encoder_soon()
        if self._early_voice:  # the job removed the profile of the voice
            self._early_voice = ""
            self._fill_voices()
        self._say_enroll(text or "Stopped.")

    def _release_encoder_soon(self) -> None:
        self._encoder_timer.start(0)

    def _say_enroll(self, text: str) -> None:
        self.enroll_text.setText(text)
        self._update()

    def _voice_selected(self) -> None:
        voice = next((voice for voice in self.voices if voice.name == self.voice_name()), None)
        if voice is None:
            self.voice_info.setText("There are no voices. Give the engine recordings of a voice to start.")
        else:
            self.voice_info.setText("A check mark makes the voice live. Remove the check mark to get your voice back.")
        if voice is not None:
            self._settings.setValue("voice", voice.name)
        self._apply_voice()
        self._update()

    def _apply_voice(self) -> None:
        """Give the live session the selected voice. The change is immediate."""
        if self._session is not None and self.voice_name():
            try:
                library.use_voice(self._converter, library.load_voice(self.voice_name()))
            except ValueError as failure:
                self.status.setText(str(failure))

    def _train(self) -> None:
        """Train the decoder on the recordings of the voice in bold. The result is a second voice."""
        name, variant = self.voice_name(), self.variant()
        if library.trained_path(name).exists():
            QMessageBox.information(self, APP_NAME, f"The voice '{name}' is a trained copy.")
            return
        answer = QMessageBox.question(
            self, APP_NAME,
            f"Train the engine on the recordings of '{name}'?\n\n"
            "The training takes 4 to 5 minutes, and more time while the live voice is on. "
            "The first time, it downloads PyTorch (200 MB).\n\n"
            f"The result is a second voice, '{library.trained_name(name)}'. It is nearer to the recordings. "
            "Select one voice and then the other, and keep the voice that you prefer.")
        if answer != QMessageBox.StandardButton.Yes:
            return
        self._start_training(name, variant, "The engine starts the training…")

    def _start_training(self, name: str, variant: str, text: str, hints: str = "", automatic: bool = False) -> None:
        """Train a copy of the voice `name`. `hints` is the advice about its recordings, which stays in view at the end.

        An `automatic` training is one that the user did not ask for. It leaves the performance cores for a live voice,
        and a new voice stops it."""
        beside_live = automatic or self._session is not None
        self._auto_training = automatic
        self.enroll_bar.setValue(0)
        self._say_enroll(text)
        self._start_job(
            "enroll", lambda job: library.train_voice(name, variant, job.progress.emit, job.cancelled, beside_live),
            lambda trained: self._trained(trained, hints),
            lambda failure: self._not_trained(name, failure, hints),
            self._enroll_progress)

    def _not_trained(self, name: str, failure: str, hints: str) -> None:
        self._auto_training = False
        self._say_enroll(f"The voice '{name}' is ready. It has no trained copy: {failure or 'the training stopped.'}{hints}")
        self._make_waiting_voice()

    def _make_waiting_voice(self) -> None:
        """Make the voice that the user gave during an automatic training."""
        waiting, self._waiting_voice = self._waiting_voice, None
        if waiting:
            self.add_voice(*waiting)

    def _trained(self, name: str, hints: str = "") -> None:
        self._auto_training = False
        self._say_enroll(f"The voice '{name}' is ready. Compare it with the voice that it came from.{hints}")
        current = self.voice_name()  # a person who selected a different voice during the training keeps that voice
        self._fill_voices(name if library.trained_name(current) == name else current)
        self._apply_voice()
        self._make_waiting_voice()

    def _rename(self) -> None:
        name = self.voice_name()
        new_name, accepted = QInputDialog.getText(self, "Rename the voice", "Name", text=name)
        if accepted and new_name.strip():
            try:
                self._fill_voices(library.rename_voice(name, new_name))
            except (ValueError, OSError) as failure:
                QMessageBox.warning(self, APP_NAME, str(failure))

    def _delete(self) -> None:
        name = self.voice_name()
        answer = QMessageBox.question(self, APP_NAME, f"Delete the voice '{name}'? The recordings stay where they are.")
        if answer == QMessageBox.StandardButton.Yes:
            if self._session is not None:
                self.stop_live()
            library.delete_voice(name)
            self._fill_voices()

    # ---------------------------------------------------------------- live

    def toggle_live(self) -> None:
        if self._session is not None:
            self.stop_live()
        else:
            self.start_live()

    def start_live(self) -> None:
        if self._engine_job is not None or self._session is not None or not self.voice_name():
            return
        self._stop_playing()
        try:
            input_device, _ = self._device(self.input_box, "input")
            output_device, _ = self._device(self.output_box, "output")
        except ValueError as failure:
            self.status.setText(str(failure))
            return
        name, variant = self.voice_name(), self.variant()

        def work(job: Job):
            converter = self._ready_converter(variant, name)
            library.load_speaker(converter)
            return converter, self.sound.open_session(converter, input_device, output_device)

        self.status.setText("The engine starts…")
        self._start_job("start", work, self._live_started, self._engine_failed)

    def _switch_live(self, on: bool) -> None:
        """The user put the check mark on a voice, or removed it."""
        if on:
            self._stop_wanted = False
            self.start_live()
        elif self._session is not None:
            self.stop_live()
        elif self._engine_job is not None and self._engine_job.kind == "start":
            self._stop_wanted = True
            self._update()

    def _live_started(self, outcome) -> None:
        self._converter, self._session = outcome
        self._live_figures = {"since": time.monotonic(), "breaks": 0, "input_gaps": 0, "compute_ms": 0.0, "microphone_peak": 0.0}
        if self._stop_wanted:
            self._stop_wanted = False
            self.stop_live()
            return
        self._set_route(self._all_programs())
        self._last_stats = time.monotonic()
        self._apply_voice()  # the selection can be different from the one at the start
        self.status.setText(f"{self._live_text()} Speak now.")
        self._update()

    def _live_text(self) -> str:
        text = f"Live with the voice '{self.voice_name()}'"
        if self._route_failed:
            return text + ". Windows did not change its default microphone: select 'CABLE Output' as the microphone in the other program."
        return text + (" in all programs." if self._settings.value("microphone_before", "") else ".")

    def _set_route(self, on: bool) -> None:
        """Make the virtual cable the default microphone of Windows, or give Windows its microphones back.

        The settings file keeps the microphones that Windows had, so a start after a crash can give them back."""
        before = self._settings.value("microphone_before", "")
        self._route_failed = False
        try:
            if on and not before:
                cable, now = self.sound.cable_microphone(), self.sound.default_microphones()
                self._settings.setValue("microphone_before", "|".join(now))
                self._settings.sync()
                self.sound.set_default_microphones([cable] * len(now))
            elif not on and before:
                self._settings.remove("microphone_before")
                self._settings.sync()
                self.sound.set_default_microphones(before.split("|"))
        except OSError as failure:
            _log(repr(failure))
            self._route_failed = on

    def stop_live(self, text: str = "") -> None:
        if self._session is None:
            return
        if self._live_test_since is not None:
            self._finish_live_test(play=False)
        session, self._session = self._session, None
        figures = self._live_figures
        _log(f"live ended: {time.monotonic() - figures['since']:.0f} s, variant {self._cache[0] if self._cache else '?'}, "
             f"exclusive {session.exclusive}, breaks {figures['breaks']}, input gaps {figures['input_gaps']}, "
             f"longest block {figures['compute_ms']:.0f} ms, microphone peak {figures['microphone_peak']:.3f}")
        try:
            session.stop()
            library.save_speaker(self._converter)
        except Exception as failure:
            _log(repr(failure))
        self._converter.reset()
        self._converter = None
        if not self._restart_wanted:  # a session that starts again keeps the microphone of Windows where it is
            self._set_route(False)
        self.status.setText(text)
        self._update()
        if self._restart_wanted:
            self._restart_wanted = False
            self.start_live()

    def _setting_changed(self) -> None:
        self._settings.setValue("variant", self.variant())
        self._settings.setValue("input", self.input_box.currentData() or "")
        self._settings.setValue("output", self.output_box.currentData() or "")
        self._echo_wanted = self.echo_check.isChecked()
        self._settings.setValue("echo_filter", "1" if self._echo_wanted else "")
        if self.sender() is self.output_box:
            self._settings.setValue("output_chosen", "1")
        self._output_changed()
        for device_box in (self.input_box, self.output_box):
            device_box.setToolTip(device_box.currentText())
        if self._session is not None:  # a different device or quality needs a new session
            self._restart_wanted = True
            self.stop_live()

    def _output_changed(self) -> None:
        try:
            _, name = self._device(self.output_box, "output")
        except ValueError:
            name = ""
        if self._all_programs():
            self.output_note.setText("While a voice has the check mark, the voice is the default microphone of Windows. "
                                     "You do not hear the voice. To hear it, use 'Record a test'. Keep this window open.")
        elif "cable input" in name.lower():
            self.output_note.setText("Other programs get the voice when their microphone is 'CABLE Output'.")
        elif any(word in name.lower() for word in _SPEAKER_WORDS):
            self.output_note.setText("Use headphones for Start. With loudspeakers, the microphone hears the "
                                     "converted voice. 'Record a test' is also possible with loudspeakers.")
        else:
            self.output_note.setText("")
        self.output_note.setVisible(bool(self.output_note.text()))

    def _ready_converter(self, variant: str, name: str):
        """The converter for `variant` with the voice `name`. Runs in a job thread."""
        voice = library.load_voice(name)
        if self._cache is None or self._cache[0] != variant:
            self._cache = None  # release the models of the other variant first
            converter = library.converter(variant)
            library.use_voice(converter, voice)  # the warm-up needs a voice
            converter.warm_up()
            self._cache = (variant, converter)
        converter = self._cache[1]
        converter.echo_filter = self._echo_wanted
        converter.reset()
        library.use_voice(converter, voice)
        return converter

    def _engine_failed(self, text: str) -> None:
        self._stop_wanted = False
        self._set_route(False)
        self.status.setText(text)
        self._update()

    # ---------------------------------------------------------------- test recording

    def toggle_test(self) -> None:
        if self._session is not None:  # the test is the voice that the other programs get
            if self._live_test_since is not None:
                self._finish_live_test()
            elif self._engine_job is None:
                self._stop_playing()
                self._session.record_start()
                self._live_test_since = time.monotonic()
                self._update()
        elif self._recording_since is not None:
            self._finish_test()
        elif self._engine_job is None and self._session is None and self.voice_name():
            self._stop_playing()
            try:
                input_device, _ = self._device(self.input_box, "input")
                self.sound.record(input_device)
            except (ValueError, RuntimeError) as failure:
                self.status.setText(str(failure))
                return
            self._recording_since = time.monotonic()
            self._update()

    def _finish_live_test(self, play: bool = True) -> None:
        """Make the result from the voice that the live session made since 'Record a test'."""
        self._live_test_since = None
        samples = self._session.record_stop()
        if len(samples) < _DEVICE_RATE:
            self.result_text.setText("The recording is too short. Speak for some seconds.")
        else:
            self._result, self._result_file = (samples, _DEVICE_RATE), None
            self.result_text.setText(f"Your test in the voice '{self.voice_name()}'.")
            if play:
                self.toggle_play()
        self._update()

    def _finish_test(self) -> None:
        from .dsp import Downsampler

        self._recording_since = None
        recorded = self.sound.record_stop()
        if len(recorded) < _DEVICE_RATE:
            self.status.setText("The recording is too short. Speak for some seconds.")
            self._update()
            return
        name, variant = self.voice_name(), self.variant()

        def work(job: Job):
            samples = Downsampler(_DEVICE_RATE // _ENGINE_RATE).process(recorded)
            converter = self._ready_converter(variant, name)
            library.load_speaker(converter)
            out = library.convert_samples(converter, samples, job.progress.emit, job.cancelled, keep_speaker=True)
            library.save_speaker(converter)  # the live session then knows the person at the microphone
            return out, name

        self.status.setText("The engine converts the test…")
        self._start_job("test", work, self._test_ready, self._engine_failed)

    def _test_ready(self, outcome) -> None:
        samples, name = outcome
        self._result, self._result_file = (samples, _ENGINE_RATE), None
        self.result_text.setText(f"Your test in the voice '{name}'.")
        self.status.setText("")
        self._update()
        self.toggle_play()

    # ---------------------------------------------------------------- file conversion

    def _browse_convert(self) -> None:
        file, _ = QFileDialog.getOpenFileName(self, "A recording of speech", self._last_folder(), _audio_filter())
        if file:
            self._settings.setValue("folder", str(Path(file).parent))
            self.convert_file(Path(file))

    def convert_file(self, source: Path) -> None:
        source = Path(source)
        if self._session is not None or self._recording_since is not None:
            self._say_result("Stop the live voice first.")
            return
        if self._engine_job is not None:
            return
        if not self.voice_name():
            self._say_result("Make a voice first.")
            return
        if not source.is_file():
            self._say_result("Give one audio file.")
            return
        self._stop_playing()
        name, variant = self.voice_name(), self.variant()

        def work(job: Job):
            import soundfile as sf

            from .enroll import load_clip

            job.progress.emit(0.0, "Read the file")
            samples = load_clip(source)
            if len(samples) < _ENGINE_RATE // 2:
                raise ValueError("The file has no audio.")
            converter = self._ready_converter(variant, name)
            out = library.convert_samples(converter, samples, job.progress.emit, job.cancelled)
            output = _free_file(source.with_name(f"{source.stem} ({name}).wav"))
            sf.write(output, out, _ENGINE_RATE)
            return out, output

        self._result = self._result_file = None
        self._say_result(f"The engine converts {source.name}…")
        self.convert_bar.setValue(0)
        self._start_job("convert", work, self._converted, self._convert_failed, self._convert_progress)

    def _convert_progress(self, part: float, text: str) -> None:
        self.convert_bar.setValue(int(part * 1000))

    def _converted(self, outcome) -> None:
        samples, output = outcome
        self._result, self._result_file = (samples, _ENGINE_RATE), output
        self._say_result(f"Saved {output.name}.")

    def _convert_failed(self, text: str) -> None:
        self._say_result(text or "Stopped.")

    def _say_result(self, text: str) -> None:
        self.result_text.setText(text)
        self._update()

    def toggle_play(self) -> None:
        if self.sound.playing():
            self.sound.play_stop()
        elif self._result is not None and self._live_test_since is None:
            try:
                self.sound.play(self._result[0], self._result[1], self._listen_device())
            except Exception as failure:
                self.result_text.setText(f"Cannot play: {failure}")
        self._update()

    def _stop_playing(self) -> None:
        if self.sound.playing():
            self.sound.play_stop()

    # ---------------------------------------------------------------- shared

    def _start_job(self, kind: str, work, on_done, on_failed, on_progress=None, on_early=None) -> None:
        """Run `work` in a thread. `kind` is "enroll" for a voice profile; all other kinds use the converter."""
        job = Job(work, self)
        job.kind = kind
        job.handlers = (on_done, on_failed)
        job.done.connect(self._job_done)
        job.failed.connect(self._job_failed)
        job.stopped.connect(self._job_failed)
        if on_progress:
            job.progress.connect(on_progress)
        if on_early:
            job.early.connect(on_early)
        if kind == "enroll":
            self._enroll_job = job
        else:
            self._engine_job = job
        self._update()
        job.start()

    def _job_done(self, result) -> None:
        self._job_end(self.sender(), 0, result)

    def _job_failed(self, text: str = "") -> None:
        self._job_end(self.sender(), 1, text)

    def _job_end(self, job: Job, handler: int, value) -> None:
        if job is self._enroll_job:
            self._enroll_job = None
        elif job is self._engine_job:
            self._engine_job = None
        job.handlers[handler](value)
        job.deleteLater()
        self._update()

    def _update(self) -> None:
        """Set what each control shows and permits, from the state of the window."""
        live, recording = self._session is not None, self._recording_since is not None
        live_test = self._live_test_since is not None
        engine_busy, enrolling = self._engine_job is not None, self._enroll_job is not None
        starting = engine_busy and self._engine_job.kind == "start" and not self._stop_wanted
        self.voice_list.set_live(live or starting)
        has_voice = bool(self.voice_name()) and self.quality_box.count() > 0
        playing = self.sound.playing()

        self.voice_menu_button.setEnabled(has_voice and not enrolling)
        self.browse_button.setEnabled(not enrolling)
        self.enroll_row.setVisible(enrolling)
        self.enroll_text.setVisible(bool(self.enroll_text.text()))

        self.start_button.setText("Stop" if live else "Start")
        self.start_button.setEnabled(has_voice and not engine_busy and not recording)
        self.test_button.setText("Stop the recording" if recording or live_test else "Record a test")
        self.test_button.setEnabled(has_voice and not engine_busy)
        self.quality_box.setEnabled(not engine_busy and not recording)
        self.echo_check.setEnabled(not engine_busy and not recording)
        for device_box in (self.input_box, self.output_box):
            device_box.setEnabled(not engine_busy and not recording)

        converting = engine_busy and self._engine_job.kind == "convert"
        self.convert_button.setEnabled(has_voice and not live and not engine_busy and not recording)
        self.convert_row.setVisible(converting)
        self.result_row.setVisible(bool(self.result_text.text()))
        self.play_button.setVisible(self._result is not None and not converting)
        self.play_button.setText("Stop" if playing else "Play")
        self.play_button.setEnabled(not live_test and not recording and not engine_busy)
        self.show_button.setVisible(self._result_file is not None and not converting)
        if not self.quality_box.count():
            self.status.setText("The models are not installed. Refer to README.md, section 'Install'.")
        elif not has_voice and not live:
            self.status.setText("")
        elif not live and not engine_busy and not recording and (not self.status.text() or self.status.text() == _IDLE_TEXT):
            self.status.setText(_IDLE_TEXT)

        self._fit()

    def _fit(self) -> None:
        """Keep the window high enough for its content. A text that goes to a second line does not make the window higher by itself."""
        layout = self.layout()
        if layout.hasHeightForWidth():
            self.setMinimumHeight(layout.totalHeightForWidth(self.width()))

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if event.size().width() != event.oldSize().width():
            self._fit()

    def _tick(self) -> None:
        levels = (0.0, 0.0)
        if self._session is not None:
            levels = self._session.levels()
            self._live_figures["microphone_peak"] = max(self._live_figures["microphone_peak"], levels[0])
            now = time.monotonic()
            if not self._session.running():
                self.stop_live(self._failure_text())
            elif now - self._last_stats >= 1.0:
                self._last_stats = now
                try:
                    stats = self._session.stats()
                except RuntimeError as failure:
                    _log(repr(failure))
                    self.stop_live("The engine stopped on an error.")
                else:
                    text = f"{self._live_text()} Delay {stats.latency_ms:.0f} ms."
                    figures = self._live_figures
                    figures["breaks"] += stats.dropouts
                    figures["input_gaps"] += stats.input_gaps
                    figures["compute_ms"] = max(figures["compute_ms"], stats.compute_ms_max)
                    if stats.dropouts:
                        text += f" The computer was busy: {_count(stats.dropouts, 'break')} in the sound."
                    if self._live_test_since is not None:
                        text += f" Recording. Speak now. {int(now - self._live_test_since)} s"
                    self.status.setText(text)
            if self._live_test_since is not None and now - self._live_test_since >= _TEST_SECONDS:
                self._finish_live_test()
        elif self._recording_since is not None:
            levels = (self.sound.record_level(), 0.0)
            seconds = time.monotonic() - self._recording_since
            self.status.setText(f"Recording. Speak now. {int(seconds)} s")
            if seconds >= _TEST_SECONDS:
                self._finish_test()
        for index, (meter, level) in enumerate(zip(self.meters, levels)):
            shown = max(0.0, _METER_FLOOR_DB + 20 * math.log10(level)) if level > 0 else 0.0
            self._meter_values[index] = max(shown, self._meter_values[index] - 3.0)  # fall slowly, so the eye can follow
            meter.setValue(int(self._meter_values[index]))
        wanted = "Stop" if self.sound.playing() else "Play"
        if self.play_button.text() != wanted:
            self.play_button.setText(wanted)

    def _failure_text(self) -> str:
        try:
            self._session.stats()
        except RuntimeError as failure:
            _log(repr(failure))
            return "The engine stopped on an error."
        return "A sound device stopped. Select the devices again, then press Start."

    def _escape(self) -> None:
        if self._recording_since is not None:
            self.sound.record_stop()
            self._recording_since = None
            self.status.setText("")
            self._update()
        elif self._session is not None:
            self.stop_live()
        elif self.sound.playing():
            self.sound.play_stop()

    def _explain_calls(self) -> None:
        if self.output_box.findData(_ALL_PROGRAMS) >= 0:
            steps = ("1. Select the output 'All programs'.\n"
                     "2. Put a check mark on a voice.\n\n"
                     "The voice is then the default microphone of Windows, and each program that uses the default "
                     "microphone gets the voice. Remove the check mark to get your voice back.\n\n"
                     "A program that names a different microphone does not change. In that program, select "
                     "'CABLE Output' as the microphone.")
        else:
            steps = ("Windows needs a virtual cable for this. VB-CABLE is free (vb-audio.com/Cable).\n\n"
                     "1. Install VB-CABLE, then start this program again.\n"
                     "2. Select the output 'All programs'.\n"
                     "3. Put a check mark on a voice.")
        QMessageBox.information(self, "Use the voice in other programs", steps)

    def open_paths(self, paths: list[Path]) -> None:
        """Files that the user dropped on the shortcut of the program."""
        self.showNormal()
        self.raise_()
        self.activateWindow()
        if paths:
            self.add_voice(paths)

    def closeEvent(self, event) -> None:
        self._restart_wanted = False
        for job in (self._enroll_job, self._engine_job):
            if job is not None:
                job.cancel()
        if self._engine_job is not None:
            self._engine_job.wait(5)  # a session that starts now must be there to stop
            QApplication.processEvents()
        if self._recording_since is not None:
            self.sound.record_stop()
        self._stop_playing()
        self.stop_live()
        self._set_route(False)
        self._settings.setValue("geometry", self.saveGeometry())
        self._settings.sync()
        event.accept()


def _audio_filter() -> str:
    """The file types for a file dialog. "All files" is there because FFmpeg reads more types than the list has."""
    from .enroll import MEDIA_SUFFIXES

    return f"Audio and video ({' '.join('*' + suffix for suffix in sorted(MEDIA_SUFFIXES))});;All files (*)"


def _local_paths(mime) -> list[Path]:
    return [Path(url.toLocalFile()) for url in mime.urls() if url.isLocalFile()] if mime.hasUrls() else []


def _auto_convert():
    """Let Windows change the sample rate, so that a device with a different rate can record and play."""
    import sounddevice as sd

    return sd.WasapiSettings(auto_convert=True)


def _spoken(seconds: float) -> str:
    if seconds < 90:
        return f"{seconds:.0f} s"
    return f"{seconds / 60:.0f} min"


def _count(number: int, word: str) -> str:
    return f"{number} {word}{'' if number == 1 else 's'}"


def _free_file(path: Path) -> Path:
    """`path`, or the same name with a number when the file is there."""
    candidate, number = path, 1
    while candidate.exists():
        number += 1
        candidate = path.with_name(f"{path.stem} {number}{path.suffix}")
    return candidate


def _open_folder(path: Path) -> None:
    """Show `path` in the Explorer. A file is selected in its folder."""
    if path.is_file():
        subprocess.Popen(["explorer", f"/select,{path}"])
    else:
        path.mkdir(parents=True, exist_ok=True)
        subprocess.Popen(["explorer", str(path)])


def _log(text: str) -> None:
    try:
        log = library.VOICES / _LOG.name  # a test moves the voices folder
        log.parent.mkdir(parents=True, exist_ok=True)
        with log.open("a", encoding="utf-8") as file:
            file.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')}  {text.rstrip()}\n")
    except OSError:
        pass


def _send_to_running_window(paths: list[str]) -> bool:
    """Give the paths to the window that is open already. False when there is none."""
    socket = QLocalSocket()
    socket.connectToServer(_SERVER_NAME)
    if not socket.waitForConnected(300):
        return False
    socket.write(json.dumps(paths).encode("utf-8"))
    socket.waitForBytesWritten(1000)
    socket.disconnectFromServer()
    return True


def main() -> None:
    paths = [str(Path(argument).resolve()) for argument in sys.argv[1:] if Path(argument).exists()]
    if sys.platform == "win32":
        import ctypes

        # Without this, the taskbar shows the window with the icon of Python.
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("voice-engine.app")
    app = QApplication(sys.argv[:1])
    app.setApplicationName(APP_NAME)
    if _send_to_running_window(paths):
        return

    def on_error(kind, value, trace) -> None:
        text = "".join(traceback.format_exception(kind, value, trace))
        _log(text)
        QMessageBox.critical(None, APP_NAME, f"The program found an error. The details are in {_LOG}.\n\n{value!r}")

    sys.excepthook = on_error
    VOICES.mkdir(parents=True, exist_ok=True)
    library.preload_speaker_encoder()  # while the window opens, so that a first voice is ready in less than 1 second
    window = MainWindow()
    window._want_encoder()  # starts the time after which the window releases the encoder
    server = QLocalServer(app)
    QLocalServer.removeServer(_SERVER_NAME)
    server.listen(_SERVER_NAME)

    def on_connection() -> None:
        socket = server.nextPendingConnection()
        socket.waitForReadyRead(1000)
        try:
            more = [Path(path) for path in json.loads(bytes(socket.readAll().data()).decode("utf-8") or "[]")]
        except ValueError:
            more = []
        window.open_paths(more)

    server.newConnection.connect(on_connection)
    window.show()
    if paths:
        QTimer.singleShot(0, lambda: window.open_paths([Path(path) for path in paths]))
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
