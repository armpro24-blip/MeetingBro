const { test } = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const os = require("node:os");
const Module = require("node:module");

test("desktop recognition settings and backend lifecycle", async t => {
  const profile = fs.mkdtempSync(path.join(os.tmpdir(), "recognition-"));
  t.after(() => fs.rmSync(profile, { recursive: true, force: true }));
  const handlers = {};
  const register = (name, fn) => { handlers[name] = fn; };
  const app = { getPath: () => profile, whenReady: () => Promise.resolve(), on() {} };
  const electron = {
    app, ipcMain: { handle: register, on: register },
    screen: { getPrimaryDisplay: () => ({ workAreaSize: { width: 1280, height: 800 } }) },
    BrowserWindow: class { setMenu() {} setMenuBarVisibility() {} loadURL() {} },
    Menu: { setApplicationMenu() {} },
  };
  const launches = [];
  class BackendSupervisor {
    state = "ready";
    start({ env }) { launches.push(env); }
    restart(options) { this.start(options); }
    info() { return {}; }
  }
  let installed = false;
  const model = { valid: async () => installed, ensureModel: async () => { installed = true; } };
  const ensure = t.mock.method(model, "ensureModel");
  const original = Module._load;
  t.mock.method(Module, "_load", function (id, ...args) {
    if (id === "electron") return electron;
    if (id === "./backend.cjs") return { BackendSupervisor };
    if (id === "./enhanced-model.cjs") return model;
    return original.call(this, id, ...args);
  });
  const cpu = t.mock.method(os, "availableParallelism", () => 8);
  const memory = t.mock.method(os, "freemem", () => 4 * 1024 ** 3);
  const store = require("./settings-store.cjs");
  assert.equal(store.readSettings().enhancedRecognition, false);
  fs.writeFileSync(store.settingsPath(), JSON.stringify({ previewBackend: "qwen3", whisperSize: "base" }));
  require("./main.cjs");
  await new Promise(resolve => setImmediate(resolve));
  const invoke = (name, value) => handlers["meetingbro:" + name]({}, value);
  const toggle = enabled => invoke("set-enhanced-recognition", enabled);
  const preview = () => launches.at(-1).MEETINGBRO_PREVIEW_ASR_BACKEND;
  assert.equal(preview(), "qwen3"); // legacy manual nonportable
  assert.equal(store.readSettings().enhancedRecognition, false);
  await invoke("save-settings", { enhancedRecognition: true });
  assert.equal(store.readSettings().enhancedRecognition, false);

  app.isPackaged = true;
  await invoke("retry-backend");
  assert.equal(preview(), "shared");
  cpu.mock.mockImplementation(() => 7);
  await assert.rejects(toggle(true), /logical CPUs/);
  cpu.mock.mockImplementation(() => 8);
  memory.mock.mockImplementation(() => 4 * 1024 ** 3 - 1);
  await assert.rejects(toggle(true), /free memory/);
  memory.mock.mockImplementation(() => 4 * 1024 ** 3);
  invoke("set-session-active", true);
  await assert.rejects(toggle(true), /Stop the meeting/);
  invoke("set-session-active", false);
  assert.equal(ensure.mock.callCount(), 0);

  const before = launches.length;
  ensure.mock.mockImplementationOnce(async () => { throw new Error("offline"); });
  await assert.rejects(toggle(true), /offline/);
  ensure.mock.mockImplementationOnce(async () => invoke("set-session-active", true));
  await assert.rejects(toggle(true), /Stop the meeting/);
  assert.equal(launches.length, before);
  assert.equal(store.readSettings().enhancedRecognition, false);
  invoke("set-session-active", false);
  await toggle(true);
  assert.equal(preview(), "qwen3");
  const dir = path.join(profile, "models", "qwen3");
  assert.equal(ensure.mock.calls.at(-1).arguments[0], dir);
  assert.equal(launches.at(-1).MEETINGBRO_PREVIEW_QWEN3_MODEL_DIR, dir);
  assert.equal(launches.at(-1).MEETINGBRO_PREVIEW_QWEN3_PROVIDER, "cpu");
  assert.equal(launches.at(-1).MEETINGBRO_WHISPER_SIZE, "base");
  await invoke("save-settings", { enhancedRecognition: false });
  assert.equal(store.readSettings().enhancedRecognition, true);

  memory.mock.mockImplementation(() => 0);
  await invoke("retry-backend");
  assert.equal(preview(), "shared");
  memory.mock.mockImplementation(() => 4 * 1024 ** 3);
  installed = false;
  await invoke("retry-backend");
  assert.equal(preview(), "shared");
  installed = true;
  await invoke("retry-backend");
  assert.equal(preview(), "qwen3");
  invoke("set-session-active", true);
  await assert.rejects(toggle(false), /Stop the meeting/);
  invoke("set-session-active", false);
  await toggle(false);
  assert.equal(preview(), "shared");
  assert.equal(launches.at(-1).MEETINGBRO_PREVIEW_QWEN3_MODEL_DIR, undefined);
  assert.equal(store.readSettings().enhancedRecognition, false);
  assert.equal(ensure.mock.callCount(), 3);
});
