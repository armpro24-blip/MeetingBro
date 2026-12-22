"""Short offline Windows 0.2.7 benchmark. Requires 64-bit Python, pywin32 and psutil.

Use a trusted, assembled disposable desktop, never a personal installation.
Optionally simulate limited CPU affinity and aggregate job commit (not physical RAM).
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import tempfile
import time
import uuid

import psutil
import pywintypes  # Load pywin32 DLLs before importing win32job.
import win32api
import win32job as job
import win32process as process

from check_windows_package import HOOK

MIB = 1024 ** 2
SAMPLE_SHA256 = "a7015aaf104eed151d275c81204d5e3b2586f406b1e9d764c1eff39901c0f028"


def run_job(root, cpus, commit_mib):
    handle = job.CreateJobObject(None, str(uuid.uuid4()))
    info = job.JobObjectExtendedLimitInformation
    limits = job.QueryInformationJobObject(handle, info)
    basic = limits["BasicLimitInformation"]
    basic["LimitFlags"] = job.JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    if cpus:
        basic["LimitFlags"] |= job.JOB_OBJECT_LIMIT_AFFINITY
        basic["Affinity"] = sum(1 << cpu for cpu in cpus)
    if commit_mib:
        basic["LimitFlags"] |= job.JOB_OBJECT_LIMIT_JOB_MEMORY
        limits["JobMemoryLimit"] = commit_mib * MIB
    job.SetInformationJobObject(handle, info, limits)

    env = {k: os.environ[k] for k in ("SystemRoot", "WINDIR", "NUMBER_OF_PROCESSORS", "PROCESSOR_ARCHITECTURE")}
    for key in ("USERPROFILE", "APPDATA", "LOCALAPPDATA", "TEMP", "TMP"):
        env[key] = str(root)
    env["PATH"] = str(Path(env["SystemRoot"]) / "System32")
    exe = str(root / "MeetingBro.exe")
    cmd = subprocess.list2cmdline([exe, "--disable-audio-output", "--disable-audio-input",
                                  "--disable-gpu", "--no-proxy-server",
                                  "--host-resolver-rules=MAP * ~NOTFOUND, EXCLUDE 127.0.0.1"])
    available = minimum = psutil.virtual_memory().available
    start = time.time()
    proc, thread, _, _ = process.CreateProcess(
        exe, cmd, None, None, False, process.CREATE_SUSPENDED, env, str(root), process.STARTUPINFO())
    try:
        try:
            job.AssignProcessToJobObject(handle, proc)
        except Exception:
            win32api.TerminateProcess(proc, 1)
            raise
        process.ResumeThread(thread)
        deadline = time.monotonic() + 210
        while True:
            usage = job.QueryInformationJobObject(handle, job.JobObjectBasicAccountingInformation)
            if not usage["ActiveProcesses"]:
                break
            if time.monotonic() >= deadline:
                raise TimeoutError("Desktop job did not exit")
            minimum = min(minimum, psutil.virtual_memory().available)
            time.sleep(0.25)
        limits = job.QueryInformationJobObject(handle, info)
        if process.GetExitCodeProcess(proc) or usage["TotalProcesses"] < 2:
            raise RuntimeError("Desktop job failed")
        return dict(start=start, availableMiB=available // MIB, minAvailableMiB=minimum // MIB,
                    processes=usage["TotalProcesses"], affinityMask=limits["BasicLimitInformation"]["Affinity"],
                    commitLimitMiB=limits["JobMemoryLimit"] // MIB,
                    peakJobCommitMiB=limits["PeakJobMemoryUsed"] // MIB,
                    cpuSeconds=(usage["TotalUserTime"] + usage["TotalKernelTime"]) / 1e7)
    finally:
        handle.Close()


def benchmark(source, root, cpus, commit_mib, *, workspace_backend=False):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 8765))
    shutil.copytree(source, root, dirs_exist_ok=True, copy_function=shutil.copyfile,
                    ignore=shutil.ignore_patterns("profile"))
    resources = root / "resources"
    sample = resources / "data/sample_en.wav"
    if (json.loads((resources / "app/package.json").read_bytes())["version"] != "0.2.7"
            or hashlib.sha256(sample.read_bytes()).hexdigest() != SAMPLE_SHA256):
        raise ValueError("Expected 0.2.7 with its original sample")
    if workspace_backend:
        app = Path(__file__).resolve().parents[1] / "app"
        for module in ("main.py", "session/manager.py"):
            shutil.copyfile(app / "backend/meetingbro" / module, resources / "app/backend/meetingbro" / module)
        shutil.copyfile(app / "frontend/electron/backend.cjs", resources / "app/electron/backend.cjs")
    launcher = resources / "app/electron/main.cjs"
    code = launcher.read_text(encoding="utf-8")
    replay = (Path(__file__).parent / "portable/short.js").read_text(encoding="utf-8")
    marker = "Menu.setApplicationMenu(null);"
    if code.count(marker) != 1 or code.count("new BrowserWindow({") != 1:
        raise RuntimeError("Unexpected launcher")
    code = code.replace("new BrowserWindow({", "new BrowserWindow({show:false,")
    for phase in ("sample", "reopen"):
        result = root / (phase + ".json")
        if result.exists():
            raise ValueError("Not a clean test desktop")
        call = f"({replay})({json.dumps(phase == 'reopen')})"
        hook = HOOK.replace('RESULT, "passed"', "RESULT, JSON.stringify(passed)")
        hook = hook.replace("RESULT,", json.dumps(result.name) + ",").replace("REPLAY_CALL", json.dumps(call))
        launcher.write_text(code.replace(marker, hook), encoding="utf-8")
        stats = run_job(root, cpus, commit_mib)
        raw = result.read_text(encoding="utf-8")
        if not raw.startswith("{"):
            raise RuntimeError(f"{raw}: {stats}")
        data = json.loads(raw)
        stats["readyMs"] = round(data.pop("started") - stats.pop("start") * 1000)
        if phase == "sample":
            for kind in ("Preview", "Formal"):
                elapsed = data[f"first{kind}Ms"]
                stats[f"launchTo{kind}Ms"] = (
                    stats["readyMs"] + data["readyToRunningMs"] + elapsed if elapsed is not None else None
                )
        print(json.dumps(dict(phase=phase, **stats, **data)), flush=True)
    log = (root / "profile/logs/backend.log").read_text(encoding="utf-8")
    if not all(token in log for token in ("whisper_device=cpu", "compute=int8", str(resources / "small"))):
        raise RuntimeError("Missing CPU small int8 evidence")
    if not any(p.read_text(encoding="utf-8").strip() for p in (root / "profile/exports").rglob("*.md")):
        raise RuntimeError("Missing Markdown export")
    print("CPU small int8, History and nonempty Markdown export verified")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("desktop", type=Path)
    parser.add_argument("--cpus", type=int)
    parser.add_argument("--commit-mib", type=int)
    parser.add_argument("--workspace-backend", action="store_true",
                        help="Overlay workspace main.py, session/manager.py and backend.cjs in the disposable copy")
    args = parser.parse_args()
    allowed = psutil.Process().cpu_affinity()
    if args.cpus is not None and not 1 <= args.cpus <= len(allowed):
        parser.error("Choose an available logical processor count")
    if args.commit_mib is not None and args.commit_mib <= 0:
        parser.error("Choose a positive job commit limit")
    print(json.dumps(dict(logicalCPUs=len(allowed), totalMiB=psutil.virtual_memory().total // MIB)))
    with tempfile.TemporaryDirectory(prefix="MeetingBro short ") as tmp:
        benchmark(args.desktop.resolve(), Path(tmp), allowed[:args.cpus] if args.cpus else [],
                  args.commit_mib, workspace_backend=args.workspace_backend)
