"""Build MeetingBro from installed frontend dependencies and a clean x64 CPython distribution."""

import argparse
import json
import shutil
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
FRONTEND = ROOT / "app/frontend"
MODULES = FRONTEND / "node_modules"
BACKEND_MODULES = {
    "": "desktop_guard exporter hardware main schemas",
    "asr": "base faster_whisper_adapter qwen3_asr_adapter streaming streaming_whisper_adapter",
    "audio": "capture devices enhancement loopback mixed vad",
    "diarization": "base energy neural",
    "llm": "openai_compatible ollama",
    "session": "manager preview_schedule profiles",
    "storage": "db",
    "summarization": "base heuristic llm",
    "translation": "base llm passthrough",
}


def copy_runtime(runtime: Path, target: Path) -> None:
    target.mkdir()
    for name in ("python.exe", "python3.dll", "python312.dll", "vcruntime140.dll",
                 "vcruntime140_1.dll", "LICENSE.txt"):
        shutil.copyfile(runtime / name, target / name)
    # pip --target puts command wrappers with absolute build paths in site-packages/bin.
    skip = shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo", "*.pdb", ".env*", "*.db",
                                  "*.sqlite*", ".cache", ".pytest_cache")

    def exclude(folder: str, files: list[str]) -> set[str]:
        ignored = set(skip(folder, files))
        if Path(folder) == runtime / "Lib/site-packages":
            ignored.update({"bin", "dotenv"})
            ignored.update(name for name in files if name.startswith("python_dotenv-"))
        return ignored

    for name in ("DLLs", "Lib"):
        shutil.copytree(runtime / name, target / name, copy_function=shutil.copyfile, ignore=exclude)


def bundle_model(model: Path, output: Path) -> None:
    target = output / "resources/small"
    target.mkdir()
    for name in ("config.json", "model.bin", "tokenizer.json", "vocabulary.txt"):
        shutil.copyfile(model / name, target / name)
    shutil.copyfile(ROOT / "scripts/windows-notices.txt", output / "notices/SOURCES.txt")


def build(runtime: Path, model: Path, output: Path) -> None:
    if output.is_relative_to(runtime) or output.is_relative_to(model):
        raise ValueError("Output must be outside the input runtime and model")
    output.mkdir()
    electron = MODULES / "electron/dist"
    shutil.copyfile(electron / "electron.exe", output / "MeetingBro.exe")
    for pattern in ("*.dll", "*.pak", "*.bin", "icudtl.dat", "vk_swiftshader_icd.json",
                    "LICENSE", "LICENSES.chromium.html", "version"):
        for file in electron.glob(pattern):
            shutil.copyfile(file, output / file.name)
    (output / "locales").mkdir()
    for file in (electron / "locales").glob("*.pak"):
        shutil.copyfile(file, output / "locales" / file.name)

    notices = output / "notices"
    notices.mkdir()
    shutil.copyfile(ROOT / "LICENSE", notices / "MeetingBro.txt")
    for name in ("react", "react-dom", "scheduler"):
        shutil.copyfile(MODULES / name / "LICENSE", notices / f"{name}.txt")

    resources = output / "resources"
    build_app(resources / "app")
    (resources / "data").mkdir()
    shutil.copyfile(ROOT / "data/sample_en.wav", resources / "data/sample_en.wav")
    copy_runtime(runtime, resources / "runtime")
    bundle_model(model, output)


def build_app(app: Path, version: str | None = None) -> None:
    (app / "electron").mkdir(parents=True)
    for name in ("main.cjs", "backend.cjs", "preload.cjs", "settings-store.cjs", "enhanced-model.cjs"):
        shutil.copyfile(FRONTEND / "electron" / name, app / "electron" / name)
    version = version or json.loads((FRONTEND / "package.json").read_text(encoding="utf-8"))["version"]
    package = {"name": "MeetingBro", "main": "electron/main.cjs", "version": version}
    (app / "package.json").write_text(json.dumps(package), encoding="utf-8")
    subprocess.run([
        "node", "--input-type=module", "-e",
        "import {build} from 'vite'; await build({envFile:false, publicDir:false,define:{__PORTABLE__:'true'},"
        "build:{outDir:process.argv[1], emptyOutDir:false}})", str(app / "dist")
    ], cwd=FRONTEND, check=True)

    for folder, modules in BACKEND_MODULES.items():
        package_dir = Path("backend/meetingbro") / folder
        (app / package_dir).mkdir(parents=True, exist_ok=True)
        for module in ["__init__", *modules.split()]:
            file = package_dir / f"{module}.py"
            shutil.copyfile(ROOT / "app" / file, app / file)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path, help="Local faster-whisper-small directory")
    parser.add_argument("--output", required=True, type=Path, help="New directory, must not exist")
    args = parser.parse_args()
    build(args.runtime.resolve(), args.model.resolve(), args.output.resolve())
