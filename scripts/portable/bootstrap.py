"""Assemble the portable desktop on first launch using only pinned artifacts."""
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import urllib.parse
import urllib.request
import zipfile


PAYLOAD = Path(__file__).resolve().parent
HOSTS = {"files.pythonhosted.org", "download.pytorch.org", "github.com", "huggingface.co"}
MODEL_FILES = ("config.json", "model.bin", "tokenizer.json", "vocabulary.txt")


def fetch(folder, entry):
    name, (url, digest) = entry
    parsed = urllib.parse.urlsplit(url)
    if (parsed.scheme != "https" or parsed.netloc not in HOSTS or Path(name).name != name
            or not (name.endswith(".whl") or name in (*MODEL_FILES, "electron.zip"))):
        raise ValueError("Unexpected portable dependency")
    target = folder / name
    h = hashlib.sha256()
    with urllib.request.urlopen(url, timeout=90) as response, target.open("xb") as f:
        if not response.url.startswith("https://"):
            raise ValueError("Insecure download redirect")
        while chunk := response.read(1024 * 1024):
            h.update(chunk)
            f.write(chunk)
    if h.hexdigest() != digest:
        raise ValueError(f"Checksum mismatch: {name}")
    return name


def install_packages(wheels, runtime):
    # The standalone interpreter is private to this build. Never use global pip.
    env = dict(os.environ, PIP_CONFIG_FILE=os.devnull)
    subprocess.run([
        sys.executable, "-I", "-B", "-m", "pip", "--isolated", "--disable-pip-version-check",
        "--no-cache-dir", "install", "-q", "--no-index", "--only-binary=:all:",
        "--no-deps", "--no-compile", "--no-warn-script-location",
        "--target", str(runtime / "Lib/site-packages"), *map(str, sorted(wheels.glob("*.whl"))),
    ], env=env, check=True)


def assemble(root):
    desktop = root / "desktop"
    if desktop.exists():
        raise FileExistsError("Use a fresh folder. Existing desktop and profile left untouched.")
    inputs = json.loads((PAYLOAD / "windows.lock.json").read_text(encoding="utf-8"))
    with tempfile.TemporaryDirectory(dir=root, prefix="mb-") as work:
        cache = Path(work)
        build = cache / "app"
        print("Downloading verified desktop components...", flush=True)
        with concurrent.futures.ThreadPoolExecutor(4) as pool:
            jobs = [pool.submit(fetch, cache, item) for item in inputs.items()]
            for i, job in enumerate(concurrent.futures.as_completed(jobs), 1):
                print(f"Verified {i}/{len(inputs)}: {job.result()}", flush=True)

        print("Preparing the desktop...", flush=True)
        with zipfile.ZipFile(cache / "electron.zip") as archive:
            for info in archive.infolist():
                if info.filename != "resources/default_app.asar":
                    archive.extract(info, build)
        (build / "electron.exe").rename(build / "MeetingBro.exe")
        resources = build / "resources"
        shutil.copytree(PAYLOAD / "app", resources / "app")
        shutil.copytree(PAYLOAD / "data", resources / "data")
        model = resources / "small"
        model.mkdir()
        for name in MODEL_FILES:
            (cache / name).rename(model / name)
        runtime = resources / "runtime"
        # Copy only the fresh interpreter, without its installer or development tools.
        source = Path(sys.executable).parent
        runtime.mkdir()
        for name in ("python.exe", "python3.dll", "python312.dll", "vcruntime140.dll",
                     "vcruntime140_1.dll", "LICENSE.txt"):
            shutil.copyfile(source / name, runtime / name)
        for folder in ("DLLs", "Lib"):
            shutil.copytree(source / folder, runtime / folder, ignore=shutil.ignore_patterns(
                "site-packages", "__pycache__", "ensurepip", "test", "*.pyc", "*.pdb"))
        print("Preparing offline transcription...", flush=True)
        install_packages(cache, runtime)
        subprocess.run([runtime / "python.exe", "-I", "-B", "-c",
                        "import fastapi, soundcard, sounddevice, soundfile, faster_whisper, silero_vad"],
                       check=True, cwd=runtime)
        (build / "READY").write_text("ok\n", encoding="ascii")
        build.rename(desktop)


if __name__ == "__main__":
    try:
        assemble(Path.cwd())
    except Exception as exc:
        # Keep paths, signed redirect URLs and environment details out of the GUI.
        print(f"Setup failed ({type(exc).__name__}). Check internet and free space, then retry.", flush=True)
        sys.exit(1)
