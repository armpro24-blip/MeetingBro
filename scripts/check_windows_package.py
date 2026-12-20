"""Smoke-test an unused Windows portable in a disposable copy with no device discovery."""

import json
import os
import shutil
import socket
import subprocess
import tempfile
from pathlib import Path


HOOK = """
Menu.setApplicationMenu(null);
require("electron").session.defaultSession.webRequest.onBeforeRequest((request, done) => {
  done({cancel: request.url.includes("/audio/devices")});
});
const deadline = Date.now() + 90000;
const timer = setInterval(async () => {
  const state = supervisor.info().state;
  if (state === "ready" || state === "failed" || Date.now() > deadline) {
    clearInterval(timer);
    const mounted = await mainWindow.webContents.executeJavaScript(
      "document.getElementById('root').childElementCount > 0"
    );
    try {
      if (state !== "ready" || !mounted) throw Error(state);
      const denied = await fetch(supervisor.httpBase() + "/config");
      if (denied.status !== 403) throw Error("Missing desktop protection");
      const passed = await mainWindow.webContents.executeJavaScript(REPLAY_CALL);
      if (!passed) throw Error("History mismatch");
      require("node:fs").writeFileSync(RESULT, "passed");
    } catch (error) {
      require("node:fs").writeFileSync(RESULT, String(error));
    }
    app.quit();
  }
}, 500);
"""


def check(source: Path, preview_model: Path | None = None) -> None:
    if (source / "profile").exists():
        raise ValueError("Use a fresh build, not a personal installation")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 8765))
    root = Path(tempfile.mkdtemp(prefix="MeetingBro smoke "))
    print(f"Test copy: {root}", flush=True)
    shutil.copytree(source, root, dirs_exist_ok=True, copy_function=shutil.copyfile)
    if preview_model:
        cache = root / "profile/models/qwen3"
        (cache / "tokenizer").mkdir(parents=True)
        for name in ("conv_frontend.onnx", "encoder.int8.onnx", "decoder.int8.onnx",
                     "tokenizer/merges.txt", "tokenizer/vocab.json", "tokenizer/tokenizer_config.json"):
            shutil.copyfile(preview_model / name, cache / name)
    launcher = root / "resources/app/electron/main.cjs"
    code = launcher.read_text(encoding="utf-8")
    for marker, replacement in [
        ("Menu.setApplicationMenu(null);", HOOK),
        ("new BrowserWindow({", "new BrowserWindow({show:false,"),
    ]:
        if code.count(marker) != 1:
            raise RuntimeError("Update the smoke hook for the current launcher")
        code = code.replace(marker, replacement)
    replay = (Path(__file__).parent / "portable/replay.js").read_text(encoding="utf-8")
    env = {key: os.environ[key] for key in ("SystemRoot", "WINDIR", "NUMBER_OF_PROCESSORS", "PROCESSOR_ARCHITECTURE")}
    for key in ("USERPROFILE", "APPDATA", "LOCALAPPDATA", "TEMP", "TMP"):
        env[key] = str(root)
    env["PATH"] = str(Path(env["SystemRoot"]) / "System32")
    phases = ("enable", "sample", "reopen", "disable", "shared") if preview_model else ("sample", "reopen")
    for phase in phases:
        result = root / (phase + ".txt")
        call = f"({replay})({json.dumps(phase == 'reopen')})"
        if preview_model:
            if phase in ("enable", "disable"):
                enabled = json.dumps(phase == "enable")
                call = (f"window.meetingbro.setEnhancedRecognition({enabled})"
                        f".then(s => s.enhancedRecognition === {enabled})")
            else:
                expected = "shared" if phase == "shared" else "qwen3"
                check_backend = ("""fetch("http://127.0.0.1:8765/config").then(r => r.json())"""
                                 f".then(c => c.preview_backend === '{expected}')")
                call = check_backend if phase == "shared" else f"{check_backend}.then(ok => ok && {call})"
        launcher.write_text(code.replace("REPLAY_CALL", json.dumps(call)).replace(
            "writeFileSync(RESULT,", f"writeFileSync({json.dumps(result.name)},"), encoding="utf-8")
        subprocess.run(
            [str(root / "MeetingBro.exe"), "--disable-audio-output", "--disable-audio-input",
             "--disable-gpu", "--no-proxy-server"],
            cwd=root, env=env, check=True, timeout=210, creationflags=subprocess.CREATE_NO_WINDOW,
        )
        if result.read_text() != "passed":
            raise RuntimeError(f"{phase} failed: {result.read_text()}")
    exports = root / "profile/exports"
    if not any("Synthetic correction" in p.read_text(encoding="utf-8") for p in exports.rglob("*.md")):
        raise RuntimeError("Missing corrected transcript in export")
    log = (root / "profile/logs/backend.log").read_text(encoding="utf-8")
    if preview_model and "Qwen3 preview ASR prewarm completed" not in log:
        raise RuntimeError("Missing Qwen3 prewarm evidence")
    for expected in ("127.0.0.1:8765", "whisper_device=cpu", "compute=int8", str(root / "resources/small")):
        if expected not in log:
            raise RuntimeError(f"Missing log evidence: {expected}")
    print("CPU int8 replay, protected API, restart, export and restore passed")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("desktop", type=Path)
    parser.add_argument("--preview-model", type=Path, help="Preload a verified model for the offline toggle test")
    args = parser.parse_args()
    check(args.desktop.resolve(), args.preview_model)
