"""Build the small Windows release ZIP, not the private offline bundle."""
import argparse
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import zipfile

from package_windows import ROOT, MODULES, build_app

SOURCE = ROOT / "scripts/portable"


def stage(root: Path, version: str) -> None:
    compiler = Path(os.environ["WINDIR"]) / "Microsoft.NET/Framework64/v4.0.30319/csc.exe"
    subprocess.run([compiler, "/nologo", "/target:winexe", "/platform:x64",
                    "/out:" + str(root / "MeetingBro.exe"), SOURCE / "Launcher.cs"], check=True)
    shutil.copyfile(ROOT / "LICENSE", root / "LICENSE")
    shutil.copyfile(SOURCE / "README.txt", root / "README.txt")
    notices = root / "notices"
    notices.mkdir()
    for name in ("react", "react-dom", "scheduler"):
        shutil.copyfile(MODULES / name / "LICENSE", notices / f"{name}.txt")
    # Vite injects its modulepreload polyfill into the production bundle.
    vite = (MODULES / "vite/LICENSE.md").read_text(encoding="utf-8")
    (notices / "vite.txt").write_text(vite.split("# Licenses of bundled dependencies")[0], encoding="utf-8")
    payload = root / "payload"
    build_app(payload / "app", version)
    (payload / "data").mkdir()
    shutil.copyfile(ROOT / "data/sample_en.wav", payload / "data/sample_en.wav")
    for name in ("bootstrap.py", "windows.lock.json"):
        shutil.copyfile(SOURCE / name, payload / name)


def build(output: Path, version: str) -> None:
    with tempfile.TemporaryDirectory() as work:
        root = Path(work)
        stage(root, version)
        with zipfile.ZipFile(output, "x", zipfile.ZIP_DEFLATED) as archive:
            for file in sorted(root.rglob("*")):
                if not file.is_file():
                    continue
                if file.suffix not in {".js", ".css", ".html", ".json", ".cjs", ".py", ".txt", ".wav"}:
                    if file not in (root / "MeetingBro.exe", root / "LICENSE"):
                        raise ValueError(f"Unexpected file: {file.name}")
                data = file.read_bytes()
                if any("C:\\Users\\".encode(enc).lower() in data.lower() for enc in ("utf8", "utf-16-le")):
                    raise ValueError(f"Local path in {file.name}")
                archive.writestr(file.relative_to(root).as_posix(), data)
    print(hashlib.sha256(output.read_bytes()).hexdigest(), output.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--version", required=True)
    args = parser.parse_args()
    build(args.output, args.version)
