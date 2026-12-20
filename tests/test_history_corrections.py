import sqlite3
from datetime import datetime, timezone
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from meetingbro.main import app
from meetingbro.schemas import Note, SummarySnapshot, TranscriptSegment
from meetingbro.storage.db import Storage


@pytest.fixture
def history(tmp_path, monkeypatch):
    path = tmp_path / "history.db"
    db = Storage(path)
    monkeypatch.setattr(app.state, "storage", db, raising=False)
    now = datetime.now(timezone.utc)
    for meeting in ("past", "live"):
        db.create_meeting(meeting)
        db.insert_segment(TranscriptSegment(
            id=meeting + "-line", meeting_id=meeting, start_time=1, end_time=4,
            text="Monday", original_language="en", translations={"de": "Montag"},
            confidence=0.8, speaker_id="A", created_at=now,
        ))
    db.insert_note(Note(id="n", meeting_id="past", content="Old note", created_at=now))
    db.insert_snapshot(SummarySnapshot(
        id="r", meeting_id="past", summary_type="refined_transcript", language="en",
        time_start=1, time_end=4, content="Old conversation", created_at=now,
    ))
    db.end_meeting("past")
    # No lifespan: do not open the default database or start model workers.
    client = TestClient(app)
    try:
        yield client, path
    finally:
        client.close()
        app.state.storage.close()


TRANSCRIPT = "/meetings/past/transcript"
LINE = TRANSCRIPT + "/past-line"


def test_migration_edit_reopen_export_restore(history, tmp_path):
    client, path = history

    def reopen():
        app.state.storage.close()
        app.state.storage = Storage(path)

    app.state.storage.close()
    with sqlite3.connect(path) as legacy:
        legacy.execute("ALTER TABLE transcript_segments DROP COLUMN corrected_text")
    legacy.close()
    app.state.storage = Storage(path)
    original = client.get(TRANSCRIPT).json()[0]
    assert original["text"] == "Monday"
    assert client.patch(LINE, json={"text": "Tuesday"}).status_code == 200
    correction = "Dienstag | 周二"
    edited = client.patch(LINE, json={"text": correction}).json()
    assert edited == {**original, "text": correction, "original_text": "Monday"}
    reopen()
    assert client.get(TRANSCRIPT).json() == [edited]
    titles = {m["id"]: m["title"] for m in client.get("/meetings").json()}
    assert titles == {"past": correction, "live": "Monday"}

    def export(bilingual=False):
        result = client.post("/meetings/past/export", params={"bilingual": bilingual, "target_language": "de"},
                             json={"export_root": str(tmp_path)})
        assert result.status_code == 200
        root = Path(result.json()["export_dir"])
        return {name: (root / name).read_text(encoding="utf-8") for name in result.json()["files"]}

    files = export()
    assert "**Corrected:** " + correction in files["transcript.md"]
    assert "**Original:** Monday" in files["transcript.md"]
    assert "Old note" in files["summary.md"]
    assert "Old conversation" in files["clean_conversation.md"]
    for name in ("summary.md", "transcript.md", "clean_conversation.md"):
        assert "out of date" in files[name]
    table = export(True)["transcript.md"]
    assert r"**Corrected:** Dienstag \| 周二" in table
    assert "**Original:** Monday" in table and "| Montag |" in table

    assert client.patch(LINE, json={"text": None}).json() == original
    reopen()
    assert client.get(TRANSCRIPT).json() == [original]
    restored = export()
    assert "Monday" in restored["transcript.md"]
    assert not any("out of date" in text for text in restored.values())


def test_rejected_edits_leave_history_unchanged(history):
    client, _ = history
    before = client.get(TRANSCRIPT).json()
    for payload in ({}, {"text": "  "}, {"text": 1}):
        assert client.patch(LINE, json=payload).status_code == 422
    for url in (TRANSCRIPT + "/live-line", "/meetings/missing/transcript/past-line"):
        assert client.patch(url, json={"text": "wrong"}).status_code == 404
    assert client.patch("/meetings/live/transcript/live-line", json={"text": "wrong"}).status_code == 409
    assert client.get("/meetings/live/transcript").json()[0]["text"] == "Monday"
    assert client.get(TRANSCRIPT).json() == before
