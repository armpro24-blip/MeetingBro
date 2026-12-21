import { forwardRef, useImperativeHandle, useLayoutEffect, useMemo, useRef, useState } from "react";
import type { TranscriptSegment } from "../types";
import "./TranscriptSearch.css";

function elapsed(seconds: number) {
  const hours = Math.floor(seconds / 3600);
  const parts = [Math.floor(seconds / 60) % 60, Math.floor(seconds % 60)];
  if (hours) parts.unshift(hours);
  return parts.map((part) => String(part).padStart(2, "0")).join(":");
}

function highlight(text: string, pattern: RegExp | null) {
  if (!pattern) return text;
  return text.split(pattern).map((part, index) =>
    index % 2 ? <mark key={index}>{part}</mark> : part
  );
}

interface TranscriptSearchProps {
  segments: TranscriptSegment[];
  onSave?: (id: string, text: string | null) => Promise<void>;
  onDirtyChange?: (dirty: boolean) => void;
  busy?: boolean;
}

export interface TranscriptHandle {
  showSource: (source: TranscriptSegment[]) => void;
}

/** Search locally, counting each matching segment once. */
export const TranscriptSearch = forwardRef<TranscriptHandle, TranscriptSearchProps>(function TranscriptSearch(
  { segments, onSave, onDirtyChange, busy }, ref
) {
  const [source, setSource] = useState<TranscriptSegment[]>([]);
  const [query, setQuery] = useState("");
  const [position, setPosition] = useState(0);
  const active = useRef<HTMLElement>(null);
  const [edit, setEdit] = useState<{ id: string; text: string } | null>(null);
  const [error, setError] = useState<{ id: string; message: string } | null>(null);
  const input = useRef<HTMLInputElement>(null);
  const attempt = useRef(0);
  const [feedback, setFeedback] = useState<{ id: string; message: string } | null>(null);

  function changeQuery(value: string) {
    setSource([]);
    setQuery(value);
    setPosition(0);
    attempt.current++;
    setFeedback(null);
  }

  useImperativeHandle(ref, () => ({
    showSource(rows) {
      if (busy) return;
      if (edit) {
        if (segments.find(s => s.id === edit.id)?.text !== edit.text) return;
        finishEdit();
      }
      changeQuery("");
      setSource([...rows]); // Repeat clicks must refocus and scroll the same source.
    },
  }));

  function finishEdit() {
    setEdit(null);
    setError(null);
    onDirtyChange?.(false);
  }

  async function save(id: string, text: string | null) {
    if (!onSave) return;
    setSource([]);
    setError(null);
    attempt.current++;
    setFeedback(null);
    try {
      await onSave(id, text);
      finishEdit();
    } catch (err) {
      setError({ id, message: `Could not save correction: ${(err as Error).message}` });
    }
  }

  async function copy(segment: TranscriptSegment) {
    const current = ++attempt.current;
    const { id, start_time, speaker_id, text } = segment;
    const speaker = speaker_id ? speaker_id + ": " : "";
    setFeedback({ id, message: "Copying…" });
    try {
      await navigator.clipboard.writeText("[" + elapsed(start_time) + "] " + speaker + text);
      if (current === attempt.current) setFeedback({ id, message: "Copied" });
    } catch {
      if (current === attempt.current) {
        setFeedback({ id, message: "Copy failed. Select and copy the text manually." });
      }
    }
  }

  // Capture literal matches so split preserves the original casing and punctuation.
  const literal = query.trim().replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
  const pattern = useMemo(() => literal ? new RegExp("(" + literal + ")", "iu") : null, [literal]);
  const results = useMemo(() => segments.flatMap((segment) => {
    const translations = Object.entries(segment.translations).filter(([, text]) =>
      text.trim() && (!pattern || pattern.test(text))
    );
    if (pattern && !translations.length && !pattern.test(segment.text) &&
        !pattern.test(segment.original_text ?? "")) return [];
    return [{
      segment,
      text: highlight(segment.text, pattern),
      original: segment.original_text == null ? null : highlight(segment.original_text, pattern),
      translations: translations.map(([language, text]) => ({ language, text: highlight(text, pattern) })),
    }];
  }), [segments, pattern]);
  const current = Math.min(position, results.length - 1);
  const currentId = results[current]?.segment.id;
  const canNavigate = pattern && results.length > 1 && !edit && !busy;

  useLayoutEffect(() => {
    if (source.length) active.current?.focus({ preventScroll: true });
    active.current?.scrollIntoView({ block: source.length ? "center" : "nearest" });
  }, [query, currentId, source]);

  function move(step: number) {
    setPosition((current + step + results.length) % results.length);
  }

  if (!segments.length) return <p className="transcript-search">No transcript for this meeting.</p>;

  const articles = results.map(({ segment, text, original, translations }, index) => {
    const selected = pattern ? index === current : segment === source[0];
    return (
      <article key={segment.id} ref={selected ? active : null} tabIndex={selected ? -1 : undefined}
        aria-current={selected || undefined} className={source.includes(segment) ? "excerpt-source" : undefined}>
        <header>
          <span>{elapsed(segment.start_time)}</span>
          {segment.speaker_id}
          <button type="button" disabled={busy} onClick={() => copy(segment)}>Copy quote</button>
          {onSave && !edit && (
            <button type="button" disabled={busy} onClick={() => { setSource([]); setEdit({ id: segment.id, text: segment.text }); }}>
              Edit
            </button>
          )}
        </header>
        {feedback?.id === segment.id && <small role="status">{feedback.message}</small>}
        {segment.original_text != null && <b>Corrected</b>}
        {edit?.id === segment.id ? (
          <>
            <textarea autoFocus aria-label="Correct transcript" dir="auto" rows={3}
              value={edit.text} disabled={busy}
              onChange={(event) => {
                const text = event.target.value;
                setEdit({ ...edit, text });
                onDirtyChange?.(text !== segment.text);
              }} />
            <button type="button" disabled={busy || !edit.text.trim()} onClick={() => save(segment.id, edit.text)}>
              Save
            </button>{" "}
            <button type="button" disabled={busy} onClick={finishEdit}>
              Cancel
            </button>
          </>
        ) : (
          <p dir="auto">{text}</p>
        )}
        {segment.original_text != null && (
          <>
            <p dir="auto"><b>Original:</b> {original}</p>
            {onSave && !edit && (
              <button type="button" disabled={busy} onClick={() => save(segment.id, null)}>Restore original</button>
            )}
          </>
        )}
        {error?.id === segment.id && <p role="alert">{error.message}</p>}
        {translations.map(({ language, text }) => (
          <p key={language} lang={language} dir="auto">
            <b>{language.toUpperCase()}</b> {text}
          </p>
        ))}
      </article>
    );
  });

  return (
    <div className="transcript-search">
      <div className="transcript-tools">
        <div role="search">
          <input
            ref={input}
            disabled={!!edit || busy}
            aria-label="Search transcript and translations"
            placeholder="Search transcript and translations"
            value={query}
            onKeyDown={(event) => {
              if (canNavigate && event.key === "Enter" && !event.nativeEvent.isComposing) {
                event.preventDefault();
                move(event.shiftKey ? -1 : 1);
              }
            }}
            onChange={(event) => changeQuery(event.target.value)}
          />
          {pattern && results.length > 1 && (
            <>
              <button type="button" disabled={!canNavigate} aria-label="Previous match"
                title="Previous match (Shift+Enter)" onClick={() => move(-1)}>&uarr;</button>
              <button type="button" disabled={!canNavigate} aria-label="Next match"
                title="Next match (Enter)" onClick={() => move(1)}>&darr;</button>
            </>
          )}
          {query && (
            <button type="button" disabled={!!edit || busy} onClick={() => { changeQuery(""); input.current?.focus(); }}>
              Clear
            </button>
          )}
        </div>
        <small role="status">
          {pattern && results.length > 0 && (current + 1) + " of "}
          {results.length
            ? results.length + (results.length === 1 ? " segment" : " segments") + (pattern ? " found" : "")
            : "No matches. Try a different phrase."}
        </small>
      </div>
      {articles}
    </div>
  );
});
