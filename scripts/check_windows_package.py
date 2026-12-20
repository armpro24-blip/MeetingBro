"""Smoke-test an unused Windows portable in a disposable copy with no device discovery."""

import os
import shutil
import socket
import subprocess
import sys
import tempfile
from pathlib import Path


HOOK = """
Menu.setApplicationMenu(null);
require("electron").session.defaultSession.webRequest.onBeforeRequest((request, done) => {
  done({cancel: !request.url.startsWith("file:")});
});
const deadline = Date.now() + 90000;
const timer = setInterval(async () => {
  const state = supervisor.info().state;
  if (state === "ready" || state === "failed" || Date.now() > deadline) {
    clearInterval(timer);
    const mounted = await mainWindow.webContents.executeJavaScript(
      "document.getElementById('root').childElementCount > 0"
    );
    require("node:fs").writeFileSync("result.txt", state + " " + mounted);
    app.quit();
  }
}, 500);
"""


def check(source: Path) -> None:
    if (source / "profile").exists():
        raise ValueError("Use a fresh build, not a personal installation")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 8765))
    root = Path(tempfile.mkdtemp(prefix="MeetingBro smoke "))
    print(f"Test copy: {root}", flush=True)
    shutil.copytree(source, root, dirs_exist_ok=True, copy_function=shutil.copyfile)
    launcher = root / "resources/app/electron/main.cjs"
    code = launcher.read_text(encoding="utf-8")
    for marker, replacement in [
        ("Menu.setApplicationMenu(null);", HOOK),
        ("new BrowserWindow({", "new BrowserWindow({show:false,"),
    ]:
        if code.count(marker) != 1:
            raise RuntimeError("Update the smoke hook for the current launcher")
        code = code.replace(marker, replacement)
    launcher.write_text(code, encoding="utf-8")
    env = {key: os.environ[key] for key in ("SystemRoot", "WINDIR", "NUMBER_OF_PROCESSORS", "PROCESSOR_ARCHITECTURE")}
    for key in ("USERPROFILE", "APPDATA", "LOCALAPPDATA", "TEMP", "TMP"):
        env[key] = str(root)
    env["PATH"] = str(Path(env["SystemRoot"]) / "System32")
    subprocess.run(
        [str(root / "MeetingBro.exe"), "--disable-audio-output", "--disable-audio-input",
         "--disable-gpu", "--no-proxy-server"],
        cwd=root, env=env, check=True, timeout=120, creationflags=subprocess.CREATE_NO_WINDOW,
    )
    result = (root / "result.txt").read_text()
    if result != "ready true" or not (root / "profile/meetingbro.db").is_file():
        raise RuntimeError(f"Launch failed ({result}); see test copy profile/logs/backend.log")
    log = (root / "profile/logs/backend.log").read_text(encoding="utf-8")
    for expected in ("127.0.0.1:8765", "whisper_device=cpu", "compute=int8", str(root / "resources/small")):
        if expected not in log:
            raise RuntimeError(f"Missing log evidence: {expected}")
    print("Renderer mounted, backend ready on loopback with bundled small CPU int8 and local database")


if __name__ == "__main__":
    check(Path(sys.argv[1]).resolve())
