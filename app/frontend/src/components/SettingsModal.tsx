import { useEffect, useState } from "react";
import type { AppSettings } from "../meetingbro-bridge";
import { discoverOllama, fetchConfig, testLlm } from "../system/backendApi";
import type { BackendConfig, TestLlmResult } from "../system/backendApi";

interface SettingsModalProps {
  open: boolean;
  onClose: () => void;
  sessionActive: boolean;
  backendReady: boolean;
}

declare const __PORTABLE__: boolean;
const portable = typeof __PORTABLE__ !== "undefined" && __PORTABLE__;

const PROVIDER_PRESETS: Record<string, { baseUrl: string; model: string }> = {
  OpenAI: { baseUrl: "https://api.openai.com/v1", model: "gpt-4o-mini" },
  LongCat: { baseUrl: "https://api.longcat.chat/openai", model: "LongCat-Flash-Chat" },
};

const WHISPER_SIZES = ["auto", "tiny", "base", "small", "medium", "large-v2", "large-v3", "large-v3-turbo"];
// Large tiers are slow on CPU; surface a GPU-recommended hint when no CUDA is available.
const GPU_RECOMMENDED_SIZES = new Set(["large-v2", "large-v3", "large-v3-turbo"]);

export function SettingsModal({ open, onClose, sessionActive, backendReady }: SettingsModalProps) {
  const bridge = typeof window !== "undefined" ? window.meetingbro : undefined;
  const [settings, setSettings] = useState<AppSettings | null>(null);
  const [config, setConfig] = useState<BackendConfig | null>(null);
  const [testing, setTesting] = useState(false);
  const [discovering, setDiscovering] = useState(false);
  const [models, setModels] = useState<string[] | null>(null);
  const [discoveryError, setDiscoveryError] = useState("");
  const [testResult, setTestResult] = useState<TestLlmResult | null>(null);
  const [changingRecognition, setChangingRecognition] = useState(false);
  const [recognitionError, setRecognitionError] = useState("");
  const [saving, setSaving] = useState(false);
  const [saveNote, setSaveNote] = useState<string | null>(null);

  useEffect(() => {
    if (!open) return;
    setSaveNote(null);
    setModels(null);
    setDiscoveryError("");
    setTestResult(null);
    bridge?.getSettings?.().then(setSettings).catch(() => {});
  }, [open, bridge]);

  useEffect(() => {
    setConfig(null);
    if (!open || !backendReady) return;
    let current = true;
    fetchConfig().then(result => { if (current) setConfig(result); }).catch(() => {});
    return () => { current = false; };
  }, [open, backendReady, sessionActive]);

  if (!open) return null;

  const hasBridge = Boolean(bridge?.saveSettings);

  const update = (patch: Partial<AppSettings>) => setSettings((prev) => (prev ? { ...prev, ...patch } : prev));
  const updateLlm = (patch: Partial<AppSettings["llm"]>) => {
    setTestResult(null);
    setSettings((prev) => (prev ? { ...prev, llm: { ...prev.llm, ...patch } } : prev));
  };

  const onDiscover = async () => {
    setDiscovering(true);
    setTestResult(null);
    setDiscoveryError("");
    setModels([]);
    try {
      const result = await discoverOllama();
      setModels(result.models);
      setDiscoveryError(result.error ?? "");
    } catch {
      setDiscoveryError("Could not reach MeetingBro. Check the backend and retry.");
    } finally {
      setDiscovering(false);
    }
  };

  const local = settings?.llm.provider === "ollama";
  const compatible = settings?.llm.provider === "compatible";
  const selected = settings?.llm.ollamaModel;
  const invalid = local ? !selected || (models !== null && !models.includes(selected))
    : compatible && !settings?.llm.apiKey.trim();

  const applyProvider = (name: string) => {
    const preset = PROVIDER_PRESETS[name];
    if (preset) updateLlm({ baseUrl: preset.baseUrl, model: preset.model });
  };

  const onTest = async () => {
    if (!settings) return;
    setTesting(true);
    setTestResult(null);
    try {
      const result = await testLlm(local
        ? { provider: "ollama", model: settings.llm.ollamaModel }
        : { api_key: settings.llm.apiKey, base_url: settings.llm.baseUrl, model: settings.llm.model });
      setTestResult(result);
    } catch (err) {
      setTestResult({ ok: false, error: (err as Error).message });
    } finally {
      setTesting(false);
    }
  };

  const changeRecognition = async (enabled: boolean) => {
    if (!bridge || sessionActive) return;
    setRecognitionError("");
    setChangingRecognition(true);
    try {
      const saved = await bridge.setEnhancedRecognition(enabled);
      update({ enhancedRecognition: saved.enhancedRecognition });
    } catch (err) {
      setRecognitionError((err as Error).message);
    } finally {
      setChangingRecognition(false);
    }
  };

  const onSave = async () => {
    if (!settings || !bridge?.saveSettings) return;
    setSaving(true);
    setSaveNote(null);
    try {
      const res = await bridge.saveSettings(settings);
      if (res.restarted) setSaveNote("Saved. Restarting the backend to apply changes…");
      else if (res.startupChanged && sessionActive) setSaveNote("Saved. Changes apply after the current session ends and the backend restarts.");
      else setSaveNote("Saved.");
    } catch (err) {
      setSaveNote(`Save failed: ${(err as Error).message}`);
    } finally {
      setSaving(false);
    }
  };

  const preview = config?.preview_backend;
  const fallback = settings?.enhancedRecognition && preview && preview !== "qwen3";
  const recognitionDisabled = sessionActive || changingRecognition || saving || !backendReady;
  const recommended = config?.hardware.recommended_whisper_size;
  const cudaAvailable = Boolean(config?.cuda_available);
  const showGpuSizeHint = Boolean(settings && GPU_RECOMMENDED_SIZES.has(settings.whisperSize) && !cudaAvailable);

  return (
    <div className="modal-overlay" role="dialog" aria-modal="true" aria-label="Settings" onClick={onClose}>
      <div className="modal modal--settings" onClick={(e) => e.stopPropagation()}>
        <div className="modal__header">
          <h2>Settings</h2>
          <button type="button" className="modal__close" onClick={onClose} aria-label="Close">×</button>
        </div>

        {!hasBridge && (
          <p className="modal__notice">In-app settings are available in the desktop app. In a browser, configure the backend via its .env file.</p>
        )}

        {settings && (
          <div className="modal__body">
            <section className="settings-section">
              <h3>Summaries &amp; transcript refinement</h3>
              <p className="settings-hint">Offline mode extracts highlights from the transcript without a language model. It’s the default unless a provider is configured in the environment.</p>
              <label className="settings-field">
                <span>Provider</span>
                <select disabled={sessionActive || testing || discovering} value={settings.llm.provider}
                  onChange={(e) => updateLlm({ provider: e.target.value as AppSettings["llm"]["provider"] })}>
                  <option value="default">Default (environment or offline)</option>
                  <option value="offline">Offline only — extractive</option>
                  <option value="ollama">Local Ollama — no key</option>
                  <option value="compatible">OpenAI-compatible — API key</option>
                </select>
              </label>
              {local && <>
                <p className="settings-hint">Use a trusted local Ollama server at 127.0.0.1:11434. Live drafts can contain mistakes. Final notes use transcript quotes. No automatic downloads, cloud fallback or translation. If generation fails, you’ll see a warning and offline highlights.</p>
                <button type="button" className="settings-btn" disabled={discovering || testing} onClick={onDiscover}>
                  {discovering ? "Looking…" : "Find installed models"}
                </button>
                {!discovering && (discoveryError || models?.length === 0) && (
                  <p role="status" className="settings-hint">{discoveryError || "No local chat models found. Install one in Ollama, then search again, or choose Offline only."}</p>
                )}
                <label className="settings-field">
                  <span>Local model</span>
                  <select disabled={sessionActive || testing || !models?.length} value={selected}
                    onChange={(e) => updateLlm({ ollamaModel: e.target.value })}>
                    <option value="">Choose an installed model…</option>
                    {selected && !models?.includes(selected) && <option disabled value={selected}>{selected} ({models ? "unavailable" : "saved"})</option>}
                    {models?.map(name => <option key={name} value={name}>{name}</option>)}
                  </select>
                </label>
              </>}
              {compatible && <fieldset disabled={sessionActive || testing}>
              <p className="settings-hint">Meeting text is sent to the configured endpoint.</p>
              <label className="settings-field">
                <span>Provider preset</span>
                <select onChange={(e) => applyProvider(e.target.value)} defaultValue="">
                  <option value="" disabled>Choose…</option>
                  {Object.keys(PROVIDER_PRESETS).map((name) => <option key={name} value={name}>{name}</option>)}
                </select>
              </label>
              <label className="settings-field">
                <span>API key</span>
                <input type="password" value={settings.llm.apiKey} placeholder={config?.llm_key_masked ?? "sk-…"} onChange={(e) => updateLlm({ apiKey: e.target.value })} />
              </label>
              <label className="settings-field">
                <span>Base URL</span>
                <input type="text" value={settings.llm.baseUrl} onChange={(e) => updateLlm({ baseUrl: e.target.value })} />
              </label>
              <label className="settings-field">
                <span>Model</span>
                <input type="text" value={settings.llm.model} onChange={(e) => updateLlm({ model: e.target.value })} />
              </label>
              </fieldset>}
              {(local || compatible) && <div className="settings-actions-inline">
                <button type="button" className="settings-btn" onClick={onTest} disabled={testing || discovering || invalid}>
                  {testing ? "Testing…" : "Test connection"}
                </button>
                {testResult && (
                  <span className={`settings-test ${testResult.ok ? "is-ok" : "is-error"}`}>
                    {testResult.ok ? `✓ Connected (${testResult.latency_ms} ms)` : `✗ ${testResult.error}`}
                  </span>
                )}
              </div>}
            </section>

            <section className="settings-section">
              <h3>Speech model</h3>
              {portable ? (
                <p className="settings-hint">
                  Final transcripts use the included Whisper small model on CPU.
                </p>
              ) : (
                <>
                  <label className="settings-field">
                    <span>Model size</span>
                    <select value={settings.whisperSize} onChange={(e) => update({ whisperSize: e.target.value })}>
                      {WHISPER_SIZES.map((size) => (
                        <option key={size} value={size}>
                          {size === "auto" && recommended ? `Auto (recommended: ${recommended})` : size}
                        </option>
                      ))}
                    </select>
                  </label>
                  {showGpuSizeHint && (
                    <p className="settings-hint">
                      {settings?.whisperSize === "large-v3-turbo"
                        ? "large-v3-turbo is fastest among the large models but still GPU-recommended — on CPU it runs well below real time."
                        : "Large models are GPU-recommended — on CPU they run well below real time. Try small/medium, or large-v3-turbo if you need top accuracy."}
                    </p>
                  )}
                  <label className="settings-field">
                    <span>Compute device</span>
                    <select value={settings.whisperDevice} onChange={(e) => update({ whisperDevice: e.target.value })}>
                      <option value="auto">Auto</option>
                      <option value="cpu">CPU</option>
                      {config?.cuda_available && <option value="cuda">GPU (CUDA)</option>}
                    </select>
                  </label>
                  <label className="settings-field settings-field--inline">
                    <input type="checkbox" disabled={settings.enhancedRecognition || changingRecognition} checked={settings.previewBackend === "qwen3"} onChange={(e) => update({ previewBackend: e.target.checked ? "qwen3" : "shared" })} />
                    <span>Manual Qwen3 preview (when Enhanced recognition is off) — needs the Qwen3 model downloaded</span>
                  </label>
                </>
              )}
              <h3>Enhanced recognition: {settings.enhancedRecognition ? "on" : "off"}</h3>
              <p className="settings-hint">
                Downloads about 987 MB from Hugging Face if needed. Uses Qwen3 on CPU for live captions and Whisper for final text.
                Limited resources or missing files can switch previews to shared Whisper. Changes restart the backend immediately.
              </p>
              <p role="status" className="settings-hint">
                Backend preview: {preview === "shared" ? "shared Whisper" : preview === "qwen3" ? "Qwen3" : preview || "unknown"}.
                {fallback && " Enhanced recognition unavailable. Free resources or retry setup."}
                {changingRecognition && " Preparing recognition..."}
              </p>
              {(!settings.enhancedRecognition || fallback) && (
                <button type="button" className="settings-btn" disabled={recognitionDisabled} onClick={() => changeRecognition(true)}>
                  {fallback ? "Retry enhanced recognition" : "Enable enhanced recognition"}
                </button>
              )}
              {settings.enhancedRecognition && (
                <button type="button" className="settings-btn" disabled={recognitionDisabled} onClick={() => changeRecognition(false)}>
                  Turn off enhanced recognition
                </button>
              )}
              {sessionActive && <p className="settings-hint">Stop the meeting to change recognition.</p>}
              {recognitionError && <p role="alert" className="settings-hint">{recognitionError}</p>}
            </section>
          </div>
        )}

        <div className="modal__footer">
          {saveNote && <span className="settings-save-note">{saveNote}</span>}
          {sessionActive && <span className="settings-hint">Stop the meeting to change AI settings.</span>}
          <button type="button" className="settings-btn" onClick={onClose}>Close</button>
          <button type="button" className="settings-btn settings-btn--primary" onClick={onSave} disabled={!hasBridge || changingRecognition || saving || !settings || discovering || invalid}>
            {saving ? "Saving…" : "Save & apply"}
          </button>
        </div>
      </div>
    </div>
  );
}
