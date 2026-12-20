// User-level settings store for the desktop app.
//
// Electron is the single owner of these settings. They live in a per-user JSON
// file (outside the repo, survives reinstalls) and are injected into the Python
// backend as MEETINGBRO_* environment variables when it is spawned. The backend
// already reads those env vars at startup and process-env wins over any .env,
// so no backend persistence is needed — this file is the single source of truth
// for GUI users. (Terminal users who run scripts/start.* keep using .env.)

const { app } = require("electron");
const os = require("node:os");
const fs = require("node:fs");
const path = require("node:path");

const SETTINGS_FILE = "meetingbro-settings.json";

function settingsPath() {
  return path.join(app.getPath("userData"), SETTINGS_FILE);
}

function defaultSettings() {
  return {
    firstRunComplete: false,
    backendPort: 8765,
    llm: { provider: "default", ollamaModel: "", apiKey: "", baseUrl: "https://api.openai.com/v1", model: "gpt-4o-mini" },
    whisperSize: "auto", // auto | tiny | base | small | medium | large-v2 | large-v3
    whisperDevice: "auto", // auto | cpu | cuda
    enhancedRecognition: false,
    previewBackend: "shared", // manual nonportable preview; never authorizes downloads
  };
}

// Shallow+one-level merge so missing keys fall back to defaults without losing
// nested fields the user did set.
function withDefaults(raw) {
  const d = defaultSettings();
  if (!raw || typeof raw !== "object") return d;
  return {
    ...d,
    ...raw,
    enhancedRecognition: raw.enhancedRecognition === true,
    llm: { ...d.llm, provider: raw.llm?.apiKey ? "compatible" : "default", ...raw.llm },
  };
}

function readSettings() {
  try {
    const text = fs.readFileSync(settingsPath(), "utf-8");
    return withDefaults(JSON.parse(text));
  } catch (err) {
    if (err && err.code !== "ENOENT") {
      console.warn("[settings] failed to read settings, using defaults:", err.message);
    }
    return defaultSettings();
  }
}

function writeSettings(partial) {
  const next = withDefaults({ ...readSettings(), ...(partial || {}) });
  if (partial && partial.llm) next.llm = { ...readSettings().llm, ...partial.llm };
  const dir = app.getPath("userData");
  fs.mkdirSync(dir, { recursive: true });
  const target = settingsPath();
  const tmp = `${target}.tmp`;
  fs.writeFileSync(tmp, JSON.stringify(next, null, 2), "utf-8");
  fs.renameSync(tmp, target); // atomic replace
  return next;
}

// Settings that only take effect at backend startup (changing them requires a
// backend restart). Changing anything else (audio source, languages, runtime
// profile, vocabulary) is applied live over the WebSocket and never restarts.
const STARTUP_KEYS = ["backendPort", "llm", "whisperSize", "whisperDevice", "previewBackend", "enhancedRecognition"];

function startupSignature(settings) {
  const s = withDefaults(settings);
  return JSON.stringify({
    backendPort: s.backendPort,
    llm: s.llm,
    whisperSize: s.whisperSize,
    whisperDevice: s.whisperDevice,
    previewBackend: s.previewBackend,
    enhancedRecognition: s.enhancedRecognition,
  });
}

function enhancedModelDir() {
  return path.join(app.getPath("userData"), "models", "qwen3");
}

function hasEnhancedResources() {
  return os.availableParallelism() >= 8 && os.freemem() >= 4 * 1024 ** 3;
}

// Map settings -> MEETINGBRO_* env vars passed to the spawned backend.
// Empty values are omitted so they don't clobber a value the user set in .env
// (relevant only for the terminal path; the GUI path always passes the JSON).
function settingsToEnv(settings, verifiedModelDir) {
  const s = withDefaults(settings);
  const env = {};
  env.MEETINGBRO_PORT = String(s.backendPort || 8765);

  const { provider, apiKey, baseUrl, model, ollamaModel } = s.llm;
  if (provider === "ollama") {
    env.MEETINGBRO_LLM_PROVIDER = "ollama";
    env.MEETINGBRO_LLM_MODEL = ollamaModel || "";
  } else if (provider === "compatible" && apiKey) {
    env.MEETINGBRO_LLM_PROVIDER = "compatible";
    env.MEETINGBRO_LLM_API_KEY = apiKey;
    env.MEETINGBRO_LLM_BASE_URL = baseUrl;
    env.MEETINGBRO_LLM_MODEL = model;
  } else if (provider !== "default") {
    env.MEETINGBRO_LLM_PROVIDER = "offline";
  }

  if (s.whisperSize) env.MEETINGBRO_WHISPER_SIZE = s.whisperSize; // backend treats "auto" as recommended
  if (s.whisperDevice) env.MEETINGBRO_WHISPER_DEVICE = s.whisperDevice;

  if (s.enhancedRecognition && verifiedModelDir && hasEnhancedResources()) {
    env.MEETINGBRO_PREVIEW_ASR_BACKEND = "qwen3";
    env.MEETINGBRO_PREVIEW_QWEN3_MODEL_DIR = verifiedModelDir;
    env.MEETINGBRO_PREVIEW_QWEN3_PROVIDER = "cpu";
    env.MEETINGBRO_PREVIEW_FALLBACK_ON_ERROR = "1";
  } else if (!s.enhancedRecognition && !app.isPackaged && s.previewBackend === "qwen3") {
    env.MEETINGBRO_PREVIEW_ASR_BACKEND = "qwen3";
  } else {
    // "shared" reuses the formal model for previews (no separate preview model).
    env.MEETINGBRO_PREVIEW_ASR_BACKEND = "shared";
    env.MEETINGBRO_PREVIEW_WHISPER_SIZE = "shared";
  }
  return env;
}

module.exports = {
  enhancedModelDir,
  hasEnhancedResources,
  settingsPath,
  defaultSettings,
  readSettings,
  writeSettings,
  settingsToEnv,
  startupSignature,
  STARTUP_KEYS,
};
