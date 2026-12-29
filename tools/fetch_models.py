"""Download the pinned upstream files that the engine needs. Standard library only.

Run:  python tools/fetch_models.py
Then export each variant with the two commands that this script prints.

All files are free:
- MeanVC2 code and weights (ASLP-lab): Apache-2.0.
- Speaker encoder, ONNX export by kiarina of the Microsoft UniSpeech WavLM-Large
  speaker-verification model: CC BY-SA 3.0.
- GTCRN noise filter (Xiaobin Rong), ONNX file from the k2-fsa/sherpa-onnx releases: MIT.
  Only tools/train_voice.py uses it.
"""
import hashlib
import subprocess
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
UPSTREAM = ROOT / "models" / "_upstream"
SOURCE_COMMIT = "13acf84c1bf135ea5edad9c245b345289b06b33e"
WEIGHTS = "https://huggingface.co/ASLP-lab/MeanVC2/resolve/39cdd19522fe896c227da691314d9a0e3b995486/"
SPEAKER = "https://huggingface.co/kiarina/MeanVC2-ONNX/resolve/2db97430c6e315a819daa30e255e14615205a3d1/speaker/speaker.int8.onnx"
NOISE = "https://github.com/k2-fsa/sherpa-onnx/releases/download/speech-enhancement-models/gtcrn_simple.onnx"
FILES = {
    UPSTREAM / "weights" / "fastu2pp_80ms.pt": (WEIGHTS + "fastu2pp_80ms.pt", "4338739bd13e0f7718276373e9547ce1f9aa02ec0867452860df9e837f90e4d2"),
    UPSTREAM / "weights" / "fastu2pp_160ms.pt": (WEIGHTS + "fastu2pp_160ms.pt", "9a372c1b7178f564a15da1cd36901d7d0c9081a2fabf53cb6cc0d971deca4928"),
    UPSTREAM / "weights" / "meanvc2_40ms_40ms.safetensors": (WEIGHTS + "meanvc2_40ms_40ms.safetensors", "01caafec9a3991a5514df9412952d24ae3370406358a01e20e03df41f2f5d515"),
    UPSTREAM / "weights" / "meanvc2_120ms_40ms.safetensors": (WEIGHTS + "meanvc2_120ms_40ms.safetensors", "04ea21a4fb55400469e6004ae842c3e7f059f759e92946fb95123418cad5d818"),
    UPSTREAM / "weights" / "vocos.pt": (WEIGHTS + "vocos.pt", "df1f2ba9f7ac35c96832579421ee1ed913a68c3a1d2f8a6536739f902f194a93"),
    ROOT / "models" / "speaker" / "speaker.int8.onnx": (SPEAKER, "ccd31b45eb2162937b94921d6e64fdd2cf5bf77193ad6f738e85f06a914a95ca"),
    ROOT / "models" / "noise" / "gtcrn_simple.onnx": (NOISE, "e77603ac0c23dac3227dd2d7135b3a585cbee2679048aecfa886657d3ae1b534"),
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        while block := file.read(1 << 20):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    for path, (url, expected) in FILES.items():
        if path.exists() and sha256(path) == expected:
            print(f"ok       {path.relative_to(ROOT)}")
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"download {path.relative_to(ROOT)}")
        urllib.request.urlretrieve(url, path)
        if sha256(path) != expected:
            path.unlink()
            raise SystemExit(f"{path.name}: the SHA-256 does not agree with the pinned value. The file was deleted.")

    source = UPSTREAM / "MeanVC2"
    if not source.exists():
        subprocess.run(["git", "clone", "--quiet", "https://github.com/ASLP-lab/MeanVC2", str(source)], check=True)
    subprocess.run(["git", "-C", str(source), "checkout", "--quiet", SOURCE_COMMIT], check=True)

    print("\nNow export the models:")
    for variant in ("fast", "balanced", "rich", "clear"):
        print(f"  uv run tools/export_onnx.py --upstream models/_upstream/MeanVC2 "
              f"--weights models/_upstream/weights --variant {variant} --out models/{variant}")


if __name__ == "__main__":
    main()
