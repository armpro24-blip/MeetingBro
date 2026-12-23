import { useCallback, useLayoutEffect, useRef, useState } from "react";
import { TranscriptSearch, type TranscriptHandle } from "./TranscriptSearch";
import {
  correctTranscript,
  deleteMeeting,
  exportMeetingById,
  fetchMeetings,
  fetchMeetingNotes,
  fetchMeetingSummaries,
  fetchMeetingTranscript,
  finalNoteRevisions,
  type FinalNoteRevision,
  type MeetingListItem,
} from "../system/backendApi";
import type { Note, SummarySnapshot, TranscriptSegment } from "../types";

interface HistoryModalProps {
  open: boolean;
  onClose: () => void;
  currentMeetingId?: string | null;
}

interface MeetingDetail {
  transcript: TranscriptSegment[];
  summaries: SummarySnapshot[];
  notes: Note[];
  revisions: FinalNoteRevision[];
}

// Most-useful cumulative summary to show as the meeting overview, best first.
const OVERVIEW_PRIORITY: SummarySnapshot["summary_type"][] = [
  "final_summary",
  "cumulative_meeting_summary",
  "rolling_summary",
];

function formatStartedAt(iso: string): string {
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return iso;
  return d.toLocaleString(undefined, {
    year: "numeric",
    month: "short",
    day: "numeric",
    hour: "2-digit",
    minute: "2-digit",
  });
}

function formatDuration(startedAt: string, endedAt: string | null): string | null {
  if (!endedAt) return null;
  const start = new Date(startedAt).getTime();
  const end = new Date(endedAt).getTime();
  if (Number.isNaN(start) || Number.isNaN(end) || end <= start) return null;
  const totalSeconds = Math.round((end - start) / 1000);
  const minutes = Math.floor(totalSeconds / 60);
  const seconds = totalSeconds % 60;
  return minutes > 0 ? `${minutes}m ${seconds}s` : `${seconds}s`;
}

function pickOverview(summaries: SummarySnapshot[]): SummarySnapshot | null {
  for (const type of OVERVIEW_PRIORITY) {
    const match = summaries.filter((s) => s.summary_type === type).at(-1);
    if (match) return match;
  }
  return summaries.at(-1) ?? null;
}

// Match heuristic.py's one-decimal format, including Python's ties to even.
function timestamp(seconds: number) {
  return seconds % 1 === 0.25 ? Math.floor(seconds) + ".2" : seconds.toFixed(1);
}

function sentences(text: string) {
  // Match heuristic.py's _NOTE_BREAK, including German ordinal dates.
  const boundary = /(?<=[.!?])(?!(?<=(?<![\p{L}\p{N}_])(?:0?[1-9]|[12][0-9]|3[01])\.)[^\S\r\n]+(?:Januar|Februar|März|April|Mai|Juni|Juli|August|September|Oktober|November|Dezember)(?![\p{L}\p{N}_]))\s+|(?<=[。！？])|\n+/iu;
  return text.split(boundary).map(s => s.trim()).filter(Boolean);
}

function findSource(segments: TranscriptSegment[], start: string, end: string, quote: string) {
  if (Array.from(quote).length > 200) return; // Truncated excerpts aren't exact.
  let source: TranscriptSegment[] | undefined;
  for (const [i, first] of segments.entries()) {
    if (timestamp(first.start_time) !== start) continue;
    const parts = sentences(first.text);
    if (timestamp(first.end_time) === end && parts.includes(quote)) {
      if (source) return;
      source = [first];
    }
    // Offline notes can join an unfinished action to the next segment.
    const next = segments[i + 1];
    if (!next || timestamp(next.end_time) !== end || first.speaker_id !== next.speaker_id ||
        first.quality !== "ok" || next.quality !== "ok" ||
        next.start_time < first.end_time || next.start_time - first.end_time > 1) continue;
    const head = parts.at(-1);
    const tail = sentences(next.text)[0];
    if (!head || !tail) continue;
    const separator = /\p{Script=Han}$/u.test(head) && /^\p{Script=Han}/u.test(tail) ? "" : " ";
    if (quote === head + separator + tail) {
      if (source) return;
      source = [first, next];
    }
  }
  return source;
}

const noteHeading = /^## (Possible decisions|Possible follow-ups|Discussion excerpts|Mögliche Entscheidungen|Mögliche nächste Schritte|Gesprächsauszüge|可能的决策|可能的跟进事项|讨论摘录)$/;

export function HistoryModal({ open, onClose, currentMeetingId }: HistoryModalProps) {
  const [meetings, setMeetings] = useState<MeetingListItem[] | null>(null);
  const [listError, setListError] = useState<string | null>(null);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [detail, setDetail] = useState<MeetingDetail | null>(null);
  const [detailLoading, setDetailLoading] = useState(false);
  const [actionNote, setActionNote] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [dirty, setDirty] = useState(false);
  const transcript = useRef<TranscriptHandle>(null);
  const listRequest = useRef(0);
  const selection = useRef<{ id: string } | null>(null);

  const loadList = useCallback(() => {
    const request = ++listRequest.current;
    setListError(null);
    fetchMeetings()
      .then((items) => {
        if (request === listRequest.current) setMeetings(items);
      })
      .catch((err) => {
        if (request !== listRequest.current) return;
        setMeetings([]);
        setListError((err as Error).message);
      });
  }, []);

  useLayoutEffect(() => {
    if (!open) return;
    setDirty(false);
    setMeetings(null);
    setSelectedId(null);
    setDetail(null);
    setActionNote(null);
    loadList();
    return () => {
      selection.current = null;
      listRequest.current++;
    };
  }, [open, loadList]);

  const openDetail = useCallback((id: string) => {
    // Identity also distinguishes repeat selections of the same meeting.
    const request = { id };
    selection.current = request;
    setSelectedId(id);
    setDetail(null);
    setActionNote(null);
    setDetailLoading(true);
    Promise.all([fetchMeetingTranscript(id), fetchMeetingSummaries(id), fetchMeetingNotes(id),
      finalNoteRevisions(id, "GET")])
      .then(([transcript, summaries, notes, revisions]) => {
        if (selection.current !== request) return;
        setDetail({ transcript, summaries, notes, revisions });
        setDetailLoading(false);
      })
      .catch((err) => {
        if (selection.current !== request) return;
        setActionNote(`Could not load meeting: ${(err as Error).message}`);
        setDetailLoading(false);
      });
  }, []);

  async function saveCorrection(segmentId: string, text: string | null) {
    const request = selection.current;
    if (!request || !detail) return;
    setBusy(true);
    setActionNote(null);
    try {
      const updated = await correctTranscript(request.id, segmentId, text);
      if (selection.current !== request) return;
      const changed = detail.transcript.find(s => s.id === segmentId)?.text !== updated.text;
      setDetail({
        ...detail,
        transcript: detail.transcript.map(s => s.id === segmentId ? updated : s),
        revisions: changed ? detail.revisions.map(r => ({ ...r, is_current: false })) : detail.revisions,
      });
      if (detail.transcript[0]?.id === segmentId) loadList();
    } finally {
      setBusy(false);
    }
  }

  async function refreshFinalNotes() {
    const request = selection.current;
    if (!request || !detail) return;
    setBusy(true);
    setActionNote(null);
    try {
      const revisions = await finalNoteRevisions(request.id, "POST");
      if (selection.current === request) setDetail({ ...detail, revisions });
    } catch (err) {
      if (selection.current === request) setActionNote(`Could not update final notes: ${(err as Error).message}`);
    } finally {
      setBusy(false);
    }
  }

  const onExport = useCallback(async (id: string) => {
    const request = selection.current;
    setBusy(true);
    setActionNote(null);
    try {
      const result = await exportMeetingById(id);
      if (selection.current === request) setActionNote(`Exported to ${result.export_dir}`);
    } catch (err) {
      if (selection.current === request) setActionNote(`Export failed: ${(err as Error).message}`);
    } finally {
      setBusy(false);
    }
  }, []);

  const onDelete = useCallback(
    async (id: string) => {
      if (!window.confirm("Delete this meeting and all of its transcript, summaries, and notes? This cannot be undone.")) {
        return;
      }
      setBusy(true);
      setActionNote(null);
      try {
        await deleteMeeting(id);
        if (selection.current?.id === id) {
          selection.current = null;
          setSelectedId(null);
          setDetail(null);
        }
        loadList();
      } catch (err) {
        if (selection.current?.id === id) setActionNote(`Delete failed: ${(err as Error).message}`);
      } finally {
        setBusy(false);
      }
    },
    [loadList],
  );

  function canLeave() {
    return !dirty || (!busy && window.confirm("Discard your unsaved transcript correction?"));
  }

  function close() {
    if (canLeave()) onClose();
  }

  function excerpts(content: string, ids?: string[]) {
    let inSection = false;
    return content.split(/\r?\n/).map((line, index) => {
      const match = inSection && /^- (\[(\d+\.\d)-(\d+\.\d)\]) (.+)$/u.exec(line);
      if (!match) inSection = noteHeading.test(line);
      const source = match && detail && findSource(detail.transcript, match[2], match[3], match[4]);
      const grounded = source && (!ids?.length || source.every(s => ids.includes(s.id)));
      return <span key={index}>{index > 0 && "\n"}{match && grounded ? (
        <>- <button type="button" className="excerpt-time" disabled={busy || dirty}
          title="Show in transcript" aria-label={"Show in transcript " + match[1]}
          onClick={() => transcript.current?.showSource(source)}>{match[1]}</button> {match[4]}</>
      ) : line}</span>;
    });
  }

  if (!open) return null;

  const overview = detail ? pickOverview(detail.summaries) : null;
  const finished = meetings?.find(m => m.id === selectedId)?.ended_at;
  const corrected = detail?.transcript.some(s => s.original_text != null);
  const current = detail?.revisions.find(r => r.is_current);

  return (
    <div className="modal-overlay" role="dialog" aria-modal="true" aria-label="Meeting history" onClick={close}>
      <div className="modal modal--history" onClick={(e) => e.stopPropagation()}>
        <div className="modal__header">
          <h2>Meeting history</h2>
          <button type="button" className="modal__close" onClick={close} aria-label="Close">×</button>
        </div>
        <div className="modal__body history__body">
          <div className="history__list">
            {meetings === null && <p className="history__empty">Loading…</p>}
            {meetings !== null && meetings.length === 0 && (
              <p className="history__empty">
                {listError ? `Could not load history: ${listError}` : "No past meetings yet."}
              </p>
            )}
            {meetings?.map((m) => {
              const duration = formatDuration(m.started_at, m.ended_at);
              const isCurrent = currentMeetingId === m.id;
              return (
                <button
                  key={m.id}
                  type="button"
                  className={`history__item${selectedId === m.id ? " selected" : ""}`}
                  disabled={busy}
                  aria-pressed={selectedId === m.id}
                  onClick={() => {
                    if (!canLeave()) return;
                    setDirty(false);
                    openDetail(m.id);
                  }}
                >
                  <span className="history__item-title">{m.title || "(no transcript yet)"}</span>
                  <span className="history__item-meta">
                    {formatStartedAt(m.started_at)}
                    {" · "}
                    {m.segment_count} line{m.segment_count === 1 ? "" : "s"}
                    {duration ? ` · ${duration}` : isCurrent ? " · in progress" : ""}
                    {isCurrent ? " · current" : ""}
                  </span>
                </button>
              );
            })}
          </div>
          <div className="history__detail" key={selectedId}>
            {selectedId === null && <p className="history__empty">Select a meeting to view its transcript and summary.</p>}
            {selectedId !== null && detailLoading && <p className="history__empty">Loading meeting…</p>}
            {selectedId !== null && !detailLoading && detail && (
              <>
                <div className="history__detail-actions">
                  {finished && corrected && !current && (
                    <button type="button" disabled={busy || dirty} onClick={refreshFinalNotes}>
                      Update final notes offline
                    </button>
                  )}
                  <button type="button" onClick={() => onExport(selectedId)} disabled={busy || dirty}>Export</button>
                  <button type="button" className="history__delete" onClick={() => onDelete(selectedId)} disabled={busy || dirty}>Delete</button>
                </div>
                {dirty && <p role="status">Save or cancel your transcript correction before using meeting actions.</p>}
                {corrected && (
                  <p role="status">Original summaries, notes and translations may be out of date. Offline updates use saved corrections and appear only in History.</p>
                )}
                {current && (
                  <section className="history__section">
                    <h3>Updated final notes · Offline</h3>
                    <p className="history__summary">{excerpts(current.content)}</p>
                  </section>
                )}
                {detail.revisions.filter(r => !r.is_current).map(r => (
                  <details key={r.id}>
                    <summary>Outdated final notes · {formatStartedAt(r.created_at)}</summary>
                    <p className="history__summary">{r.content}</p>
                  </details>
                ))}
                <TranscriptSearch ref={transcript} key={selectedId} segments={detail.transcript} busy={busy}
                  onDirtyChange={setDirty} onSave={finished ? saveCorrection : undefined} />
                {overview && (
                  <section className="history__section">
                    <h3>{corrected || detail.revisions.length ? "Original summary" : "Summary"}</h3>
                    <p className="history__summary">
                      {!corrected && overview.summary_type === "final_summary"
                        ? excerpts(overview.content, overview.source_segment_ids) : overview.content}
                    </p>
                  </section>
                )}
                {detail.notes.length > 0 && (
                  <section className="history__section">
                    <h3>Notes</h3>
                    <ul className="history__notes">
                      {detail.notes.map((n) => <li key={n.id}>{n.content || `(${n.source_type ?? "note"})`}</li>)}
                    </ul>
                  </section>
                )}
              </>
            )}
          </div>
        </div>
        {actionNote && <div className="modal__footer"><span className="history__note">{actionNote}</span></div>}
      </div>
    </div>
  );
}
