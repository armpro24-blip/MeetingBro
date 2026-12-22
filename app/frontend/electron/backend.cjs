// Supervises the Python backend so non-technical users never open a terminal.
//
// Ported from scripts/start.ps1: locate the venv python, optionally attach to an
// already-running backend, otherwise spawn `python -m meetingbro.main`, poll
// /health until ready, and kill the process tree on quit. Status transitions are
// pushed to the renderer so the UI can show a friendly startup / error screen.

const { app } = require("electron");
const { spawn, execFile } = require("node:child_process");
const fs = require("node:fs");
const path = require("node:path");
const { createHmac } = require("node:crypto");

const HEALTH_POLL_INTERVAL_MS = 500;
const LOG_TAIL_LINES = 200;

function sleep(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

function portableEnv(settings) {
  const profile = app.getPath("userData");
  const env = {};
  for (const key of ["SystemRoot", "WINDIR", "TEMP", "TMP", "NUMBER_OF_PROCESSORS", "PROCESSOR_ARCHITECTURE"]) {
    if (process.env[key]) env[key] = process.env[key];
  }
  return {
    ...env,
    ...settings,
    PATH: path.join(process.env.SystemRoot, "System32"),
    USERPROFILE: profile,
    APPDATA: profile,
    LOCALAPPDATA: profile,
    HF_HOME: path.join(profile, "hf"),
    HF_HUB_OFFLINE: "1",
    // Keep NumPy and SciPy from reserving host-sized BLAS pools alongside Whisper.
    OPENBLAS_NUM_THREADS: "1",
    MEETINGBRO_DB: path.join(profile, "meetingbro.db"),
    MEETINGBRO_EXPORT_ROOT: path.join(profile, "exports"),
    MEETINGBRO_HOST: "127.0.0.1",
    MEETINGBRO_WHISPER_SIZE: path.join(process.resourcesPath, "small"),
    MEETINGBRO_WHISPER_DEVICE: "cpu",
    MEETINGBRO_WHISPER_CPU_THREADS: String(Math.min(4, require("node:os").availableParallelism())),
    MEETINGBRO_WHISPER_COMPUTE_TYPE: "int8",
  };
}

class BackendSupervisor {
  constructor({ onStatus, desktopToken } = {}) {
    this.desktopToken = desktopToken;
    this.onStatus = typeof onStatus === "function" ? onStatus : () => {};
    this.child = null;
    this.childExited = false;
    this.attached = false; // true when a foreign backend was already running
    this.quitting = false;
    this.port = 8765;
    this.state = "idle";
    this.detail = null;
    this.logTail = [];
    this.logStream = null;
    this._pollToken = 0;
  }

  httpBase() {
    return `http://127.0.0.1:${this.port}`;
  }
  wsBase() {
    return `ws://127.0.0.1:${this.port}`;
  }

  info() {
    return { state: this.state, detail: this.detail, httpBase: this.httpBase(), wsBase: this.wsBase(), logTail: this.logTail.slice(-40) };
  }

  _emit(state, detail) {
    this.state = state;
    this.detail = detail ?? null;
    this.onStatus(this.info());
  }

  _appendLog(line) {
    this.logTail.push(line);
    if (this.logTail.length > LOG_TAIL_LINES) this.logTail.shift();
    if (this.logStream) {
      try {
        this.logStream.write(line + "\n");
      } catch {
        /* ignore log write errors */
      }
    }
  }

  // Resolve repo paths relative to this file (app/frontend/electron/).
  _resolvePaths() {
    if (app.isPackaged) {
      return {
        backendDir: path.join(process.resourcesPath, "app", "backend"),
        venvPython: path.join(process.resourcesPath, "runtime", "python.exe"),
      };
    }
    const repoRoot = path.resolve(__dirname, "..", "..", "..");
    const backendDir = path.join(repoRoot, "app", "backend");
    const venvPython =
      process.platform === "win32"
        ? path.join(backendDir, ".venv", "Scripts", "python.exe")
        : path.join(backendDir, ".venv", "bin", "python");
    return { backendDir, venvPython };
  }

  // Validate the venv interpreter BEFORE spawning the backend: it must be
  // Python 3.12+ AND have the backend dependencies installed. A venv that
  // exists but was created with an older Python, or never had `pip install -e .`
  // run, otherwise surfaces as a cryptic ModuleNotFoundError crash in the gate.
  // We probe `fastapi` (a third-party dep) rather than the local `meetingbro`
  // package, which is importable from the cwd even when nothing is installed.
  _validateVenv(venvPython, backendDir) {
    return new Promise((resolve) => {
      const probe =
        "import sys, importlib.util; " +
        "v = sys.version_info; " +
        "print('%d.%d' % (v[0], v[1])); " +
        "print('deps_ok' if importlib.util.find_spec('fastapi') else 'deps_missing')";
      execFile(
        venvPython,
        [...(app.isPackaged ? ["-I", "-B"] : []), "-c", probe],
        { cwd: backendDir, timeout: 15000, windowsHide: true, env: app.isPackaged ? portableEnv({}) : process.env },
        (err, stdout) => {
          if (err) {
            resolve({
              ok: false,
              message: "The backend environment looks broken. Please run the installer (scripts/install) again.",
            });
            return;
          }
          const lines = String(stdout).trim().split(/\r?\n/);
          const version = (lines[0] || "").trim();
          const deps = (lines[1] || "").trim();
          const [major, minor] = version.split(".").map((n) => parseInt(n, 10));
          if (!(major > 3 || (major === 3 && minor >= 12))) {
            resolve({
              ok: false,
              message:
                `The backend environment uses Python ${version || "an unknown version"}, but MeetingBro needs ` +
                "Python 3.12 or newer. Please recreate it with the installer (scripts/install).",
            });
            return;
          }
          if (deps !== "deps_ok") {
            resolve({
              ok: false,
              message:
                "The backend environment is incomplete — its dependencies aren't installed. " +
                "Please run the installer (scripts/install) again.",
            });
            return;
          }
          resolve({ ok: true });
        },
      );
    });
  }

  _openLogStream() {
    try {
      const logDir = path.join(app.getPath("userData"), "logs");
      fs.mkdirSync(logDir, { recursive: true });
      this.logStream = fs.createWriteStream(path.join(logDir, "backend.log"), { flags: "a" });
    } catch (err) {
      console.warn("[backend] could not open log file:", err.message);
    }
  }

  // GET /health with a short timeout. Returns the parsed body or null.
  async _probeHealth(timeoutMs = 1500) {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), timeoutMs);
    try {
      // Do not disclose the API token to a process occupying the configured port.
      const guarded = app.isPackaged && this.child && !this.childExited && !this.quitting;
      const proof = label => createHmac("sha256", this.desktopToken).update(label).digest("hex");
      const headers = guarded ? { "X-MeetingBro-Health": proof("probe") } : {};
      const res = await fetch(`${this.httpBase()}/health`, { headers, signal: controller.signal, redirect: "error" });
      if (!res.ok) return null;
      if (guarded && res.headers.get("X-MeetingBro-Health") !== proof("response")) return null;
      return await res.json();
    } catch {
      return null;
    } finally {
      clearTimeout(timer);
    }
  }

  // Start (or attach to) the backend. `env` are the MEETINGBRO_* overrides.
  async start({ env = {}, port = 8765 } = {}) {
    this.port = Number(port) || 8765;
    this.quitting = false;
    this.childExited = false;
    this.attached = false;
    this._openLogStream();

    this._emit("locating");

    // If a healthy backend already answers on this port (e.g. the user ran
    // scripts/start.ps1), attach to it instead of spawning a duplicate.
    const existing = await this._probeHealth(1000);
    if (existing) {
      // An attached server ignores our explicit local-only provider settings.
      if (app.isPackaged || ["offline", "ollama"].includes(env.MEETINGBRO_LLM_PROVIDER)) {
        this._emit("failed", `Port ${this.port} is busy. Close the other backend and retry.`);
        return;
      }
      this.attached = true;
      this._appendLog(`[backend] attaching to existing backend on port ${this.port}`);
      this._emit("starting", "Found a backend already running.");
      this._pollUntilReady();
      return;
    }

    const { backendDir, venvPython } = this._resolvePaths();
    if (app.isPackaged && [backendDir, process.resourcesPath].some(dir => fs.existsSync(path.join(dir, ".env")))) {
      this._emit("failed", "Unexpected .env file in the portable installation. Use a clean copy.");
      return;
    }
    if (!fs.existsSync(venvPython)) {
      this._emit(
        "failed",
        "Setup isn't finished — the backend environment is missing. Please run the installer (scripts/install) once.",
      );
      return;
    }

    // Pre-spawn validation turns a cryptic ModuleNotFoundError into a clear,
    // actionable message (wrong Python version / dependencies not installed).
    this._emit("locating", "Checking the backend environment…");
    const venvCheck = await this._validateVenv(venvPython, backendDir);
    if (!venvCheck.ok) {
      this._appendLog(`[backend] venv validation failed: ${venvCheck.message}`);
      this._emit("failed", venvCheck.message);
      return;
    }

    this._emit("starting", "Starting MeetingBro…");
    this._appendLog(`[backend] spawning ${venvPython} -m meetingbro.main (port ${this.port})`);

    try {
      const args = app.isPackaged ? ["-E", "-s", "-B", "-X", "utf8"] : [];
      this.child = spawn(venvPython, [...args, "-m", "meetingbro.main"], {
        cwd: backendDir,
        env: app.isPackaged ? portableEnv({ ...env, MEETINGBRO_DESKTOP_TOKEN: this.desktopToken })
          : { ...process.env, ...env, MEETINGBRO_PORT: String(this.port) },
        windowsHide: true,
      });
    } catch (err) {
      this._emit("failed", `Could not start the backend: ${err.message}`);
      return;
    }

    this.child.stdout.on("data", (d) => this._appendLog(d.toString().trimEnd()));
    this.child.stderr.on("data", (d) => this._appendLog(d.toString().trimEnd()));
    this.child.on("exit", (code, signal) => {
      this.childExited = true;
      this._appendLog(`[backend] process exited code=${code} signal=${signal}`);
      if (!this.quitting && this.state !== "ready") {
        this._emit("failed", "The backend stopped unexpectedly. Check the log for details.");
      } else if (!this.quitting && this.state === "ready") {
        this._emit("failed", "The backend stopped. Click Retry to restart it.");
      }
    });

    this._pollUntilReady();
  }

  // Poll /health until the model is ready (or the process dies). We key off
  // process liveness + the `ready` flag, never a fixed timeout, because the
  // first run downloads the speech model and can legitimately take minutes.
  async _pollUntilReady() {
    const token = ++this._pollToken;
    while (!this.quitting && token === this._pollToken) {
      if (this.child && this.childExited) return; // exit handler already emitted failed
      const health = await this._probeHealth(1500);
      if (token !== this._pollToken) return;
      if (health) {
        if (health.phase === "error") {
          this._emit("failed", health.detail || "The speech model failed to load.");
          return;
        }
        if (health.ready) {
          this._emit("ready");
          return;
        }
        // alive but model still loading/downloading
        this._emit("downloading-model", "Preparing the speech model (first run may download ~460 MB)…");
      }
      await sleep(HEALTH_POLL_INTERVAL_MS);
    }
  }

  _killTree() {
    if (!this.child || this.childExited) return;
    const pid = this.child.pid;
    if (process.platform === "win32") {
      try {
        spawn("taskkill", ["/F", "/T", "/PID", String(pid)], { windowsHide: true });
      } catch {
        try {
          this.child.kill();
        } catch {
          /* ignore */
        }
      }
    } else {
      try {
        this.child.kill("SIGTERM");
        setTimeout(() => {
          if (!this.childExited) {
            try {
              this.child.kill("SIGKILL");
            } catch {
              /* ignore */
            }
          }
        }, 4000);
      } catch {
        /* ignore */
      }
    }
  }

  // Stop the spawned backend (no-op if we attached to a foreign one).
  async stop() {
    this.quitting = true;
    this._pollToken++; // cancel any in-flight poll
    if (this.attached) {
      this._emit("stopped");
      return;
    }
    this._killTree();
    // Give the tree a moment to exit so a follow-up restart binds the port cleanly.
    for (let i = 0; i < 20 && this.child && !this.childExited; i += 1) {
      await sleep(100);
    }
    this._emit("stopped");
  }

  // Restart with fresh env (used after the user changes startup-only settings).
  async restart({ env = {}, port } = {}) {
    await this.stop();
    await this.start({ env, port: port ?? this.port });
  }
}

module.exports = { BackendSupervisor };
