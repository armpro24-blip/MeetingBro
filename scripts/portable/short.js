// Executed by the Windows smoke hook inside an isolated 0.2.7 renderer.
async function shortReplay(reopen) {
  const started = Date.now();
  const wait = async predicate => {
    const deadline = Date.now() + 20000;
    while (Date.now() < deadline) {
      const value = predicate();
      if (value) return value;
      await new Promise(resolve => setTimeout(resolve, 100));
    }
    throw Error("History/export timeout");
  };
  if (reopen) {
    const q = selector => document.querySelector(selector);
    await wait(() => q(".sample-btn:not(:disabled)"));
    q(".modal__close")?.click();
    q('button[aria-label="Meeting history"]').click();
    (await wait(() => q(".history__item"))).click();
    await wait(() => q(".history__section h3") && q(".transcript-tools input"));
    (await wait(() => [...document.querySelectorAll("button:not(:disabled)")]
      .find(button => button.textContent.trim() === "Export"))).click();
    await wait(() => q(".history__note")?.textContent.includes("Exported to"));
    return { started, historyExport: true };
  }

  const stats = { started, liveSegments: 0, states: 0, observedBacklogSec: 0 };
  let stop, running;
  stats.firstPreviewMs = null;
  stats.firstFormalMs = null;
  await new Promise((resolve, reject) => {
    const ws = new WebSocket("ws://127.0.0.1:8765/ws/session?source=sample&summary_language=en&forced_language=en&runtime_profile=balanced");
    let timer;
    ws.onmessage = ({ data }) => {
      const { type, payload } = JSON.parse(data);
      if (type === "error") {
        stats.memoryError = /memory|alloc/i.test(payload.message);
        reject(Error("Sample failed: " + payload.code + " " + JSON.stringify(stats)));
      }
      if (running !== undefined && stop === undefined) {
        const elapsed = Math.round(performance.now() - running);
        if (type === "transcript_preview" && payload.segment?.text?.trim()) {
          stats.firstPreviewMs ??= elapsed;
          stats.firstPreviewText ??= payload.segment.text;
        }
        if (type === "transcript_segment" && payload.text?.trim()) {
          stats.firstFormalMs ??= elapsed;
          stats.liveSegments++;
        }
      }
      if (type !== "session_state") return;
      stats.states++;
      stats.observedBacklogSec = Math.max(stats.observedBacklogSec, payload.audio_input_backlog_seconds);
      if (!timer && payload.state === "running") {
        running = performance.now();
        stats.readyToRunningMs = Date.now() - started;
        timer = setTimeout(() => {
          stop = performance.now();
          ws.send(JSON.stringify({ type: "stop" }));
        }, 18000);
      }
      stats.sourceDrops = payload.audio_drop_total;
      stats.queueDrops = payload.audio_input_queue_drop_total;
      stats.governorSkips = payload.resource_governor_skips;
      stats.lastState = payload.state;
    };
    // Explicit Stop can close the socket without forwarding an ended state.
    ws.onclose = ({ code }) => {
      clearTimeout(timer);
      if (code !== 1000 || !stop || ![stats.sourceDrops, stats.queueDrops,
          stats.observedBacklogSec, stats.governorSkips].every(Number.isFinite))
        reject(Error("Incomplete replay, close=" + code + " " + JSON.stringify(stats)));
      else resolve();
    };
  });

  // The event stream can drain before finalization. Check persisted History
  // immediately after a clean close, without assuming receipt of a snapshot.
  const read = async path => {
    const response = await fetch("http://127.0.0.1:8765/meetings" + path);
    if (!response.ok) throw Error("History HTTP " + response.status);
    return response.json();
  };
  const [meeting] = await read("");
  const base = "/" + meeting.id;
  const notes = await read(base + "/summaries?summary_type=final_summary");
  stats.stopToHistoryNotesMs = Math.round(performance.now() - stop);
  stats.transcript = (await read(base + "/transcript"))
    .map(({ start_time, end_time, text }) => [start_time, end_time, text]);
  stats.savedSegments = stats.transcript.length;
  if (!stats.savedSegments || !notes.some(note => note.content.trim()))
    throw Error("Missing saved speech or notes: " + JSON.stringify(stats));
  return stats;
}
