"""Count the words that a model folder gets wrong, against the true text of the speech.

Run:  uv run --with sherpa-onnx --with whisper-normalizer bench/words.py <test folder> <model folder> [<model folder> ...]
          [--part even|odd|all]

The test folder has:
- `clips.npz`: the 16 kHz speech, one array for each clip;
- `clips.json`: for each clip the `text`, the `group`, and what two recognizers hear in the clip itself;
- `homes.npz`: speech of each target voice, for its mean content frame (`own|<voice>`);
- `voices.pkl`: the profile of each target voice;
- `parakeet` and `moonshine`: the two recognizers, in the form of sherpa-onnx.

No clip and no speaker is in the training speech of the engine. Use `even` to compare ideas. Use `odd` one time,
for the idea that you select. A gain on the clips that selected it can be chance.

The first model folder is the reference. The other folders also get their difference to it, with a 95% interval
over the clips. A lower word error with a lower voice match is not a gain: measure the voice match too (`bench/quality.py`)."""
import argparse
import json
import pickle
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

CONTENT_WEIGHT = 0.75
WORD_GROUPS = ("word", "cut")  # one word from a list of commands, and one word that is cut from a sentence
GROUPS = {"sentences": ("libri", "vctk", "globe", "edacc"), "clear accents": ("libri", "vctk"), "other accents": ("globe", "edacc"), "single words": WORD_GROUPS}
NOT_WORDS = {"uh", "um", "hmm", "mm", "mhm", "mmm", "ah", "er", "eh", "huh", "oh"}
JUDGES = {"parakeet": (2, 3), "moonshine": (5, 1)}  # processes, and threads for each process


def convert(job: tuple[Path, Path, int, str]) -> dict[str, np.ndarray]:
    """All the clips of one target voice. One thread: the threads of ONNX Runtime wait for each other in a loop."""
    test, model, number, part = job
    from voice_engine import cpu, library
    from voice_engine.stream import Converter

    cpu.lower_process_priority()
    clips, homes = np.load(test / "clips.npz"), np.load(test / "homes.npz")
    voices = pickle.loads((test / "voices.pkl").read_bytes())
    name = list(voices)[number]
    engine = Converter(model, threads=1)
    mean = engine.content_mean([homes[f"own|{name}"]])
    engine.set_voice(voices[name].embedding, library.DEFAULT_STRENGTH, mean, content_weight=CONTENT_WEIGHT)
    result = {}
    for i, clip in enumerate(clips.files):
        if (part != "all" and i % 2 != (part == "odd")) or i // 2 % len(voices) != number:
            continue
        engine.reset()
        engine.speaker = (np.zeros(256), 0, 0.0)  # the start of a first session
        result[clip] = np.clip(library.convert_samples(engine, clips[clip].astype(np.float32)), -1, 1).astype(np.float32)
    return result


def start(judge: str, folder: Path, threads: int) -> None:
    global recognizer
    import sherpa_onnx
    from voice_engine import cpu

    cpu.lower_process_priority()
    at, common = lambda name: str(folder / judge / name), {"tokens": str(folder / judge / "tokens.txt"), "num_threads": threads}
    if judge == "parakeet":
        recognizer = sherpa_onnx.OfflineRecognizer.from_transducer(encoder=at("encoder.int8.onnx"), decoder=at("decoder.int8.onnx"), joiner=at("joiner.int8.onnx"),
                                                                   model_type="nemo_transducer", decoding_method="greedy_search", **common)
    else:
        recognizer = sherpa_onnx.OfflineRecognizer.from_moonshine(preprocessor=at("preprocess.onnx"), encoder=at("encode.int8.onnx"),
                                                                  uncached_decoder=at("uncached_decode.int8.onnx"), cached_decoder=at("cached_decode.int8.onnx"), **common)


def hear(job: tuple[np.ndarray, bool]) -> str:
    samples, single = job
    samples = samples / max(float(np.abs(samples).max()), 1e-6) * 0.7
    before, after = (8000, 8000) if single else (3200, 4800)
    stream = recognizer.create_stream()
    stream.accept_waveform(16000, np.pad(samples, (before, after)))
    recognizer.decode_stream(stream)
    return stream.result.text


def errors(true: list[str], heard: list[str]) -> int:
    row = np.arange(len(heard) + 1)
    for i, word in enumerate(true, 1):
        before, row[0] = row[0], i
        for j, other in enumerate(heard, 1):
            before, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, before + (word != other))
    return min(int(row[-1]), len(true))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("test", type=Path)
    parser.add_argument("models", type=Path, nargs="+")
    parser.add_argument("--part", choices=("even", "odd", "all"), default="even")
    args = parser.parse_args()
    from whisper_normalizer.english import EnglishTextNormalizer

    normal = EnglishTextNormalizer()
    words = lambda text: [word for word in normal(text.lower()).split() if word not in NOT_WORDS]
    info = json.loads((args.test / "clips.json").read_text(encoding="utf-8"))
    # A single word that a recognizer does not hear in the clip itself is no test of the engine.
    clear = {name for name, clip in info.items() if clip["group"] != "word" or all(words(clip[judge]) == words(clip["text"]) for judge in ("parakeet", "whisper"))}
    wrong, total, count = [], None, len(pickle.loads((args.test / "voices.pkl").read_bytes()))
    for model in args.models:
        began, speech = time.perf_counter(), {}
        with ProcessPoolExecutor(count) as pool:
            for part in pool.map(convert, [(args.test, model, i, args.part) for i in range(count)]):
                speech.update(part)
        names = sorted(name for name in speech if name in clear)
        true = [words(info[name]["text"]) for name in names]
        sums = np.zeros((len(JUDGES), len(names)))
        for row, (judge, (processes, threads)) in zip(sums, JUDGES.items()):
            with ProcessPoolExecutor(processes, initializer=start, initargs=(judge, args.test, threads)) as pool:
                heard = pool.map(hear, [(speech[name], info[name]["group"] in WORD_GROUPS) for name in names], chunksize=4)
                row[:] = [errors(a, words(b)) for a, b in zip(true, heard)]
        wrong.append(sums)
        total = np.array([len(a) for a in true])
        print(f"{model}: {len(names)} clips, {time.perf_counter() - began:.0f} s", flush=True)
    generator = np.random.default_rng(0)
    for title, members in GROUPS.items():
        at = np.array([i for i, name in enumerate(names) if info[name]["group"] in members])
        rate = lambda sums, pick: 100 * sums.mean(0)[pick].sum(-1) / total[pick].sum(-1)
        picks = at[generator.integers(0, len(at), (2000, len(at)))]
        cells = []
        for i, sums in enumerate(wrong):
            cell = f"{rate(sums, at):.1f}% (" + ", ".join(f"{judge} {100 * row[at].sum() / total[at].sum():.1f}" for judge, row in zip(JUDGES, sums)) + ")"
            if i:
                low, high = np.percentile(rate(sums, picks) - rate(wrong[0], picks), (2.5, 97.5))
                cell += f" {rate(sums, at) - rate(wrong[0], at):+.1f} [{low:+.1f} {high:+.1f}]"
            cells.append(cell)
        print(f"{title} ({total[at].sum()} words): " + " | ".join(cells))


if __name__ == "__main__":
    main()
