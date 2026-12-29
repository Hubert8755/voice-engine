"""Microphone in, converted voice out.

Three threads share the work:

- the input callback copies microphone blocks into a queue;
- the inference thread, bound to a performance core, converts them;
- the output callback plays from a ring buffer.

The audio callbacks never run a model, so a slow block cannot stop the sound
card. The ring buffer holds a small reserve. The reserve grows by a few
milliseconds after each dropout, and the engine removes surplus audio when the
reserve stays too large, which also absorbs the clock difference between two
sound cards.
"""
from __future__ import annotations

import collections
import queue
import sys
import threading
import time
from dataclasses import dataclass

import numpy as np
import sounddevice as sd

from . import cpu
from .dsp import Downsampler, Upsampler
from .stream import SAMPLE_RATE, Converter

DEVICE_RATE = 48000
NO_DEVICE = object()  # in the place of an output device index: no sound card, a clock plays the output
_RATIO = DEVICE_RATE // SAMPLE_RATE
_DEVICE_BLOCK = 480  # 10 ms, the period of the Windows audio engine in shared mode
_EXCLUSIVE_BLOCK = 240  # 5 ms
_RESERVE_STEP_MS = 5.0
_RESERVE_LIMIT_MS = 80.0
_SURPLUS_MS = 12.0  # audio above the target that starts a trim
_SURPLUS_SECONDS = 2.0  # how long the surplus must stay before a trim
_FORCE_TRIM_SECONDS = 12.0  # trim in the middle of speech if no pause comes
_QUIET_LEVEL = 0.003  # RMS below this is a pause
_CALM_SECONDS = 10.0  # time with no dropout before the reserve goes down one step
_NO_FILL = 10**9  # no output callback ran in the period
_BACKLOG_BLOCKS = 30  # input blocks that can wait before the oldest are dropped


class _Ring:
    """Sample buffer between the inference thread and the output callback."""

    def __init__(self, capacity: int) -> None:
        self._data = np.zeros(capacity, np.float32)
        self._read = self._count = 0
        self._lock = threading.Lock()

    def __len__(self) -> int:
        return self._count

    def write(self, samples: np.ndarray) -> None:
        with self._lock:
            samples = samples[-len(self._data) :]
            overflow = self._count + len(samples) - len(self._data)
            if overflow > 0:  # drop the oldest audio; the listener must hear the present
                self._read = (self._read + overflow) % len(self._data)
                self._count -= overflow
            start = (self._read + self._count) % len(self._data)
            first = min(len(samples), len(self._data) - start)
            self._data[start : start + first] = samples[:first]
            self._data[: len(samples) - first] = samples[first:]
            self._count += len(samples)

    def read_into(self, out: np.ndarray) -> int:
        """Fill `out` from the buffer and put zeros where the buffer is empty. Return the samples read."""
        with self._lock:
            n = min(len(out), self._count)
            first = min(n, len(self._data) - self._read)
            out[:first] = self._data[self._read : self._read + first]
            out[first:n] = self._data[: n - first]
            out[n:] = 0
            self._read = (self._read + n) % len(self._data)
            self._count -= n
            return n

    def discard(self, n: int, quiet_below: float | None = None) -> bool:
        """Remove the next `n` samples. With `quiet_below`, remove them only if their RMS level is lower."""
        with self._lock:
            n = min(n, self._count)
            if quiet_below is not None and n:
                index = (self._read + np.arange(n)) % len(self._data)
                if float(np.sqrt(np.mean(self._data[index] ** 2))) >= quiet_below:
                    return False
            self._read = (self._read + n) % len(self._data)
            self._count -= n
            return True


@dataclass
class Stats:
    blocks: int = 0
    compute_ms_mean: float = 0.0
    compute_ms_max: float = 0.0
    dropouts: int = 0
    input_gaps: int = 0  # times that the sound card lost microphone samples
    trims: int = 0
    reserve_ms: float = 0.0
    latency_ms: float = 0.0


class LiveSession:
    def __init__(
        self,
        converter: Converter,
        input_device: int | None = None,
        output_device: int | object | None = None,
        *,
        reserve_ms: float = 20.0,
        exclusive_input: bool = False,
        exclusive_output: bool = False,
        gain: float = 1.0,
        input_samples: np.ndarray | None = None,
        record: bool = False,
    ) -> None:
        """`input_samples` (48 kHz) replaces the microphone and plays at real-time speed.
        `output_device=NO_DEVICE` replaces the sound card with a clock. `record` keeps the output.

        An exclusive device is not available to other programs while the session runs. Shared
        mode is used if the device refuses exclusive mode."""
        self.converter = converter
        if reserve_ms < 0:
            raise ValueError("The reserve cannot be negative.")
        self.reserve_ms = reserve_ms
        self._input: queue.SimpleQueue[np.ndarray] = queue.SimpleQueue()
        self._ring = _Ring(DEVICE_RATE * 2)
        self._started_output = False
        self._stop = threading.Event()
        self._dropouts = self._trims = self._input_gaps = 0
        self._dropouts_total = self._dropouts_seen = 0
        self._base_reserve_ms = reserve_ms
        self._calm_since = time.monotonic()
        self._compute: collections.deque[float] = collections.deque(maxlen=4096)
        self._lowest_fill = _NO_FILL
        self._window_lowest = _NO_FILL
        self._window_since = time.monotonic()
        self._underrun = False
        self._failure: BaseException | None = None
        self._peaks = [0.0, 0.0]  # the highest sample of the microphone and of the output since the last `levels`
        self.input_finished = False

        self._gain = np.float32(gain)
        self._in_stream = self._out_stream = None
        self._threads = [threading.Thread(target=self._run, name="voice-inference", daemon=True)]
        self.played: list[np.ndarray] | None = [] if record else None
        self.exclusive = {"input": False, "output": False}
        _ready_com()
        if input_samples is None:
            self._in_stream = self._open(sd.InputStream, "input", input_device, self._on_input, exclusive_input)
        else:
            self._threads.append(threading.Thread(target=self._feed, args=(input_samples,), daemon=True))
        if output_device is not NO_DEVICE:
            self._out_stream = self._open(sd.OutputStream, "output", output_device, self._on_output, exclusive_output)
        else:
            self._threads.append(threading.Thread(target=self._drain, daemon=True))

    def _open(self, stream_class, direction: str, device: int | None, callback, exclusive: bool):
        """Open a stream. Exclusive mode is tried first when asked for, then shared mode.

        Measured with the built-in audio of a Core Ultra 7 255U laptop: shared mode adds 22 ms
        for each direction, and exclusive mode with 5 ms blocks adds 4 to 5 ms.
        """
        if device is not None and device < 0:
            raise RuntimeError(f"Windows has no default {direction} device. Select one with `voice devices`.")
        try:
            most = sd.query_devices(device, direction)[f"max_{direction}_channels"]
        except (ValueError, sd.PortAudioError) as failure:
            raise RuntimeError(f"Device {device} is not an {direction} device: {failure}") from failure
        channel_options = (1, 2) if direction == "input" else (2, 1)
        error: Exception | None = None
        for use_exclusive in ((True, False) if exclusive else (False,)):
            block = _EXCLUSIVE_BLOCK if use_exclusive else _DEVICE_BLOCK
            for channels in channel_options:
                if channels > most:
                    continue
                try:
                    stream = stream_class(
                        device=device, channels=channels, callback=callback, samplerate=DEVICE_RATE, blocksize=block,
                        dtype="float32", latency=0.0 if use_exclusive else "low",
                        extra_settings=_wasapi(device, direction, use_exclusive),
                    )
                except sd.PortAudioError as failure:
                    error = failure
                    continue
                self.exclusive[direction] = use_exclusive
                return stream
        raise RuntimeError(f"Cannot open the {direction} device at {DEVICE_RATE} Hz: {error}")

    def start(self) -> None:
        cpu.disable_power_throttling()
        for thread in self._threads:
            thread.start()
        for stream in (self._out_stream, self._in_stream):
            if stream is not None:
                stream.start()

    def stop(self) -> None:
        self._stop.set()
        for stream in (self._in_stream, self._out_stream):
            if stream is not None:
                stream.close()
        for thread in self._threads:
            thread.join(timeout=2)

    @property
    def target_ms(self) -> float:
        """Audio that must stay in the output buffer: the reserve and the uneven output of the model."""
        return self.reserve_ms + self.converter.jitter_samples / SAMPLE_RATE * 1000

    def stats(self) -> Stats:
        """Figures since the last call. Raises if the inference thread stopped on an error."""
        if self._failure is not None:
            raise RuntimeError(f"The inference thread stopped: {self._failure!r}") from self._failure
        compute = [self._compute.popleft() for _ in range(len(self._compute))]
        dropouts, self._dropouts = self._dropouts, 0
        trims, self._trims = self._trims, 0
        input_gaps, self._input_gaps = self._input_gaps, 0
        mean = float(np.mean(compute)) if compute else 0.0
        device = sum(stream.latency for stream in (self._in_stream, self._out_stream) if stream is not None) * 1000
        # A sample waits for the rest of its block, then for the look-ahead of the models.
        model = (self.converter.latency_samples + self.converter.hop_samples) / SAMPLE_RATE * 1000
        resamplers = 2.0
        return Stats(len(compute), mean, max(compute, default=0.0), dropouts, input_gaps, trims, self.reserve_ms,
                     device + model + resamplers + mean + self.target_ms)

    def record_start(self) -> None:
        """Keep the output from now on. `record_stop` gives it."""
        self.played = []

    def record_stop(self) -> np.ndarray:
        """The output since `record_start`, at 48 kHz. This is the sound that the output device got."""
        blocks, self.played = self.played, None
        return np.concatenate(blocks) if blocks else np.zeros(0, np.float32)

    def levels(self) -> tuple[float, float]:
        """The highest sample of the microphone and of the converted voice since the last call (1.0 is full scale)."""
        peaks, self._peaks = self._peaks, [0.0, 0.0]
        return peaks[0], peaks[1]

    def running(self) -> bool:
        """False when the inference thread stopped or a sound card stopped its stream."""
        streams = [stream for stream in (self._in_stream, self._out_stream) if stream is not None]
        return self._failure is None and not self._stop.is_set() and all(stream.active for stream in streams)

    def _on_input(self, indata, frames, time_info, status) -> None:
        if status.input_overflow:
            self._input_gaps += 1
        if not self._stop.is_set():
            self._input.put(indata[:, 0].copy())

    def _on_output(self, outdata, frames, time_info, status) -> None:
        mono = outdata[:, 0]
        if not self._started_output:
            mono[:] = 0
        else:
            if self._ring.read_into(mono) == frames:
                self._underrun = False
            elif not self._underrun:  # one late block is one dropout, for any number of callbacks
                self._underrun = True
                self._dropouts += 1
                self._dropouts_total += 1
                limit = max(_RESERVE_LIMIT_MS, self._base_reserve_ms)
                self.reserve_ms = min(limit, self.reserve_ms + _RESERVE_STEP_MS)
            self._lowest_fill = min(self._lowest_fill, len(self._ring))
            mono *= self._gain
        played = self.played  # `record_stop` in a different thread can remove the list
        if played is not None:
            played.append(mono.copy())
        for channel in range(1, outdata.shape[1]):
            outdata[:, channel] = mono

    def _feed(self, samples: np.ndarray) -> None:
        """Stand-in for the microphone: one device block each 10 ms."""
        start = time.perf_counter()
        for i in range(0, len(samples) - _DEVICE_BLOCK + 1, _DEVICE_BLOCK):
            _sleep_until(start + (i + _DEVICE_BLOCK) / DEVICE_RATE)
            if self._stop.is_set():
                return
            self._input.put(samples[i : i + _DEVICE_BLOCK].astype(np.float32))
        self.input_finished = True

    def _drain(self) -> None:
        """Stand-in for the sound card: one device block each 10 ms."""
        start, i = time.perf_counter(), 0
        block = np.zeros((_DEVICE_BLOCK, 1), np.float32)
        while not self._stop.is_set():
            i += 1
            _sleep_until(start + i * _DEVICE_BLOCK / DEVICE_RATE)
            self._on_output(block, _DEVICE_BLOCK, None, None)

    def _run(self) -> None:
        try:
            self._convert_until_stop()
        except BaseException as failure:  # the caller gets the error from stats(); the input queue stops
            self._failure = failure
            self._stop.set()

    def _convert_until_stop(self) -> None:
        cores = cpu.performance_cores()
        if cores:
            cpu.pin_current_thread(cores[0])
        cpu.raise_current_thread_priority()
        down, up = Downsampler(_RATIO), Upsampler(_RATIO)
        while not self._stop.is_set():
            try:
                block = self._input.get(timeout=0.1)
            except queue.Empty:
                continue
            while self._input.qsize() > _BACKLOG_BLOCKS:  # the computer was busy; old speech is of no use
                block = self._input.get()
                self._dropouts += 1
            started = time.perf_counter()
            self._peaks[0] = max(self._peaks[0], float(np.abs(block).max(initial=0.0)))
            converted = self.converter.process(down.process(block))
            if len(converted) == 0:
                continue
            self._compute.append((time.perf_counter() - started) * 1000)
            audio = up.process(converted)
            self._peaks[1] = max(self._peaks[1], float(np.abs(audio).max(initial=0.0)) * float(self._gain))
            if not self._started_output:
                # The first output is shorter than one model block. Silence fills it to a full
                # block plus the reserve, so the buffer holds the reserve when the next block comes.
                full = self.converter.hop_samples * _RATIO + int(self.target_ms * DEVICE_RATE / 1000)
                self._ring.write(np.zeros(max(0, full - len(audio)), np.float32))
            self._ring.write(audio)
            self._started_output = True
            self._trim_surplus()

    def _trim_surplus(self) -> None:
        """Keep the output buffer near its reserve.

        The lowest fill in a window of some seconds is the true reserve. The window is longer
        than the output cycle of each variant, so it contains the lowest point of the cycle.
        A lowest fill that stays above the reserve is delay with no purpose, so the surplus is
        removed. The engine waits for a pause in the speech, because a cut in a pause is not heard.
        """
        now = time.monotonic()
        if self._dropouts_seen != self._dropouts_total:
            self._dropouts_seen, self._calm_since = self._dropouts_total, now
        elif now - self._calm_since > _CALM_SECONDS and self.reserve_ms > self._base_reserve_ms:
            self.reserve_ms = max(self._base_reserve_ms, self.reserve_ms - _RESERVE_STEP_MS)
            self._calm_since = now

        lowest, self._lowest_fill = self._lowest_fill, _NO_FILL
        self._window_lowest = min(self._window_lowest, lowest)
        waited = now - self._window_since
        if waited < _SURPLUS_SECONDS or self._window_lowest == _NO_FILL:
            return
        surplus = self._window_lowest - int(self.reserve_ms * DEVICE_RATE / 1000)
        if surplus < _SURPLUS_MS * DEVICE_RATE / 1000:
            self._window_lowest, self._window_since = _NO_FILL, now
            return
        force = waited > _FORCE_TRIM_SECONDS
        if self._ring.discard(surplus, None if force else _QUIET_LEVEL):
            self._trims += 1
            self._window_lowest, self._window_since = _NO_FILL, now


def _ready_com() -> None:
    """Start COM in this thread. The Windows sound functions need it in the thread that opens a device.

    Without it, the open of a device fails with "Invalid device" in a thread that is not the thread
    that started the sound library. A thread that has COM in a different mode stays as it is."""
    if sys.platform == "win32":
        import ctypes

        ctypes.windll.ole32.CoInitializeEx(None, 0)


def _wasapi(device: int | None, direction: str, exclusive: bool):
    """Windows audio settings for the device, or None when the device uses a different host API."""
    try:
        api = sd.query_hostapis(sd.query_devices(device, direction)["hostapi"])["name"]
    except Exception:
        return None
    if "WASAPI" not in api:
        return None
    return sd.WasapiSettings(exclusive=exclusive, auto_convert=not exclusive)


def _sleep_until(deadline: float) -> None:
    remaining = deadline - time.perf_counter()
    if remaining > 0:
        time.sleep(remaining)


def list_devices() -> list[tuple[int, str, str, str]]:
    """(index, direction, name, host API) for each device that the live session can use."""
    rows = []
    for index, device in enumerate(sd.query_devices()):
        api = sd.query_hostapis(device["hostapi"])["name"]
        if "WASAPI" not in api:
            continue
        direction = "input" if device["max_input_channels"] else "output"
        rows.append((index, direction, device["name"], api))
    return rows


def refresh_devices() -> None:
    """Read the device list of Windows again. Call it only when no stream is open."""
    sd._terminate()
    sd._initialize()


def default_wasapi_devices() -> tuple[int | None, int | None]:
    for api in sd.query_hostapis():
        if "WASAPI" in api["name"]:
            return tuple(index if index >= 0 else None for index in (api["default_input_device"], api["default_output_device"]))
    return None, None
