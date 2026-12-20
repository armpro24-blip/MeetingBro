// Runs in the sample-only renderer of a disposable release test copy.
async function replay(reopen) {
  const request = async (path, method = "GET", data) => {
    const response = await fetch("http://127.0.0.1:8765" + path, {
      method, headers: { "Content-Type": "application/json" }, body: JSON.stringify(data),
    });
    if (!response.ok) throw Error(path + ": " + response.status);
    return response.json();
  };
  if (!reopen) {
    await new Promise((resolve, reject) => {
      const ws = new WebSocket("ws://127.0.0.1:8765/ws/session?source=sample&summary_language=en&forced_language=en&runtime_profile=balanced");
      let segments = 0, notes = false;
      ws.onmessage = ({ data }) => {
        const { type, payload } = JSON.parse(data);
        if (type === "error") reject(Error("Sample failed: " + payload.code));
        if (type === "transcript_segment") segments++;
        if (type === "summary_snapshot" && payload.summary_type === "final_summary")
          notes = Boolean(payload.content.trim());
        if (type === "session_state" && payload.state === "ended") {
          if (segments && notes) resolve();
          else reject(Error("Missing speech or notes"));
          ws.close();
        }
      };
      ws.onclose = () => reject(Error("Session closed before completion"));
    });
  }
  const [meeting] = await request("/meetings");
  const base = "/meetings/" + meeting.id;
  const [line] = await request(base + "/transcript");
  const edit = text => request(base + "/transcript/" + line.id, "PATCH", { text });
  const corrected = "Synthetic correction";
  const revisions = base + "/final-note-revisions";
  if (!reopen) {
    const saved = await edit(corrected);
    const [notes] = await request(revisions, "POST");
    return saved.original_text === line.text && saved.text === corrected &&
      notes.is_current && Boolean(notes.content.trim());
  }
  if (line.text !== corrected || !(await request(revisions))[0]?.is_current) return false;
  const result = await request(base + "/export", "POST", {});
  if (!result.files.length || (await edit(null)).text !== line.original_text) return false;
  return (await request(revisions))[0]?.is_current === false;
}
