"""Command line: enroll a voice, speak with it, convert a file, measure speed."""
from __future__ import annotations

import argparse
import hashlib
import sys
import time
from pathlib import Path

import numpy as np

from . import library
from .library import DEFAULT_STRENGTH, MODELS, SPEAKER_MODEL, VARIANTS, VOICES  # noqa: F401  (the measurement scripts import them from here)


def main() -> None:
    parser = argparse.ArgumentParser(prog="voice", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    enroll = commands.add_parser("enroll", help="make a voice profile from recordings of the target speaker")
    enroll.add_argument("clips", type=Path, nargs="+",
                        help="audio or video files of one person, or folders that contain them. More speech "
                             "gives a closer voice")
    enroll.add_argument("--name", help="profile name (default: the name of the first file or folder)")

    live = commands.add_parser("live", help="speak into the microphone, hear the target voice")
    live.add_argument("voice", help="a profile name, or a clip to enroll now")
    live.add_argument("--input", type=int, help="input device index (see `voice devices`)")
    live.add_argument("--output", type=int, help="output device index")
    live.add_argument("--exclusive", action="store_true",
                      help="take the output device also for this program only: 18 ms less delay, "
                           "but no other program can play sound on that device")
    live.add_argument("--shared", action="store_true",
                      help="let other programs use the microphone at the same time: 18 ms more delay")
    live.add_argument("--reserve-ms", type=float, default=20.0, help="audio held ready against dropouts")
    live.add_argument("--new-speaker", action="store_true",
                      help="forget the stored measurement of the voice at the microphone (use it when a different person speaks)")
    _model_options(live)

    convert = commands.add_parser("convert", help="convert a recorded file, with the same result as the live path")
    convert.add_argument("voice")
    convert.add_argument("source", type=Path)
    convert.add_argument("output", type=Path)
    _model_options(convert)

    commands.add_parser("devices", help="list the audio devices")

    bench = commands.add_parser("bench", help="measure the conversion time on this computer")
    _model_options(bench, voice=False)

    args = parser.parse_args()
    {"enroll": _enroll, "live": _live, "convert": _convert, "devices": _devices, "bench": _bench}[args.command](args)


def _model_options(parser: argparse.ArgumentParser, voice: bool = True) -> None:
    parser.add_argument("--variant", choices=VARIANTS, default="fast",
                        help="fast: lowest delay. balanced and rich: better voice match, more delay. "
                             "clear: best voice match and fewest word errors, longest delay. "
                             "README.md gives the figures")
    parser.add_argument("--wait", action="store_true",
                        help="wait for the look-ahead audio and do not predict it: 40 ms more delay")
    parser.add_argument("--echo-filter", action="store_true",
                        help="remove the echo of the room, for a microphone that is far from the mouth: 24 ms more delay")
    parser.add_argument("--steps", type=int, default=2, help="decoder steps for each block")
    parser.add_argument("--fp32", action="store_true", help="use the full-precision models (slower)")
    if voice:
        parser.add_argument("--strength", type=float, default=DEFAULT_STRENGTH,
                            help="how hard the decoder moves to the target voice. 1.0 is the trained value. "
                                 "More gives a closer voice and more word errors")


def _converter(args):
    if args.steps < 1:
        sys.exit("--steps must be 1 or more.")
    try:
        converter = library.converter(args.variant, int8=not args.fp32, steps=args.steps, predict_lookahead=not args.wait)
    except ValueError as failure:
        sys.exit(str(failure))
    converter.echo_filter = args.echo_filter
    return converter


def _ready(args):
    """The converter with the voice of `args.voice`."""
    if not 0.5 <= args.strength <= 2.0:
        sys.exit("--strength must be between 0.5 and 2.0.")
    converter = _converter(args)
    voice = _voice(args.voice)
    library.use_voice(converter, voice, args.strength)
    return converter


def _voice(name_or_clip: str):
    """Load a profile by name, or enroll a clip or a folder of clips. Audio that was enrolled before loads from its profile."""
    from .enroll import Voice, clip_files

    profile = VOICES / f"{name_or_clip}.npz"
    if profile.exists():
        return Voice.load(profile)
    source = Path(name_or_clip)
    if not source.exists():
        sys.exit(f"'{name_or_clip}' is not a voice profile in {VOICES} and is not a file or a folder.")
    files = clip_files([source])
    digest = hashlib.sha256()
    for file in files:
        digest.update(file.read_bytes())
    profile = VOICES / f"{source.stem}-{digest.hexdigest()[:8]}.npz"
    if profile.exists():
        return Voice.load(profile)
    voice = _enroll_files(files)
    voice.save(profile)
    print(f"Saved {profile.name}.")
    return voice


def _enroll_files(files: list[Path]):
    """The voice profile of the speech in `files`, with a report."""
    try:
        result = library.enroll_files(files)
    except ValueError as failure:
        sys.exit(str(failure))
    voice = result.voice
    for file in result.skipped:
        print(f"Skipped {file}: FFmpeg cannot read it.")
    print(f"Enrolled {result.files} file{'s' if result.files > 1 else ''} in {result.seconds_taken:.1f} s: "
          f"{voice.seconds_found:.0f} s of speech, {voice.seconds_used:.0f} s used in {voice.segments} segments, "
          f"consistency {voice.consistency:.2f}.")
    if voice.seconds_other >= 1:
        print(f"The recordings have {voice.seconds_other:.0f} s of a second person. The voice is the person who speaks the most.")
    if voice.seconds_person < library.ENOUGH_SPEECH_SECONDS:
        print("More speech gives a closer voice. Recordings from different days help the most.")
    return voice


def _enroll(args) -> None:
    from .enroll import clip_files

    missing = [str(path) for path in args.clips if not path.exists()]
    if missing:
        sys.exit(f"Not found: {', '.join(missing)}")
    voice = _enroll_files(clip_files(args.clips))
    profile = VOICES / f"{args.name or args.clips[0].stem}.npz"
    voice.save(profile)
    print(f"Saved {profile}. Start with: voice live {profile.stem}")


def _live(args) -> None:
    from .live import LiveSession, default_wasapi_devices

    converter = _ready(args)
    converter.warm_up()
    if not args.new_speaker:
        library.load_speaker(converter)
    default_input, default_output = default_wasapi_devices()
    try:
        session = LiveSession(
            converter,
            args.input if args.input is not None else default_input,
            args.output if args.output is not None else default_output,
            reserve_ms=args.reserve_ms,
            exclusive_input=not args.shared,
            exclusive_output=args.exclusive and not args.shared,
        )
    except (RuntimeError, ValueError) as failure:
        sys.exit(str(failure))
    session.start()
    modes = ", ".join(f"{name} {'exclusive' if on else 'shared'}" for name, on in session.exclusive.items())
    print(f"Devices: {modes}.")
    print("Speak now. Use headphones, or the microphone hears the output. Press Ctrl+C to stop.")
    try:
        while True:
            time.sleep(2)
            s = session.stats()
            print(f"\rdelay {s.latency_ms:4.0f} ms | compute {s.compute_ms_mean:4.1f} ms (max {s.compute_ms_max:4.1f}) "
                  f"each {converter.hop_samples / 16:.0f} ms | dropouts {s.dropouts} | reserve {s.reserve_ms:.0f} ms ",
                  end="", flush=True)
    except KeyboardInterrupt:
        print()
    except RuntimeError as failure:
        sys.exit(f"\n{failure}")
    finally:
        session.stop()
        library.save_speaker(converter)


def _convert(args) -> None:
    import soundfile as sf

    from .enroll import load_clip
    from .stream import SAMPLE_RATE

    converter = _ready(args)
    samples = load_clip(args.source)
    started = time.perf_counter()
    out = library.convert_samples(converter, samples)
    elapsed = time.perf_counter() - started
    sf.write(args.output, out, SAMPLE_RATE)
    print(f"Converted {len(samples) / SAMPLE_RATE:.1f} s in {elapsed:.1f} s. Saved {args.output}.")


def _devices(args) -> None:
    from .live import default_wasapi_devices, list_devices

    defaults = default_wasapi_devices()
    for index, direction, name, _ in list_devices():
        print(f"{index:3d}  {direction:6s}  {name}{'  (default)' if index in defaults else ''}")


def _bench(args) -> None:
    from . import cpu

    converter = _converter(args)
    converter.set_voice(np.random.default_rng(0).standard_normal(256).astype(np.float32) * 0.14)
    cores = cpu.performance_cores()
    if cores:
        cpu.pin_current_thread(cores[0])
    converter.warm_up()
    rng = np.random.default_rng(1)
    hop = converter.hop_samples
    times = []
    for _ in range(400):
        started = time.perf_counter()
        converter.process((rng.standard_normal(hop) * 0.05).astype(np.float32))
        times.append((time.perf_counter() - started) * 1000)
    times = np.array(times[20:])
    hop_ms = hop / 16
    total = sum(converter.seconds.values())
    share = ", ".join(f"{name} {seconds / total * 100:.0f}%" for name, seconds in converter.seconds.items())
    print(f"variant {args.variant}, steps {args.steps}, {'fp32' if args.fp32 else 'int8'}, performance core {cores[:1]}")
    print(f"compute for each {hop_ms:.0f} ms block: median {np.median(times):.1f} ms, "
          f"95% {np.percentile(times, 95):.1f} ms, max {times.max():.1f} ms")
    print(f"real-time factor {np.mean(times) / hop_ms:.3f} ({share})")
    print(f"model delay {converter.latency_samples / 16:.0f} ms + output unevenness {converter.jitter_samples / 16:.0f} ms")


if __name__ == "__main__":
    main()
