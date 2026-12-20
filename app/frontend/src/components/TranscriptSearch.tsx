import { useRef, useState } from "react";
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

/** Search locally, counting each matching segment once. */
export function TranscriptSearch({ segments }: { segments: TranscriptSegment[] }) {
  const [query, setQuery] = useState("");
  const input = useRef<HTMLInputElement>(null);
  const attempt = useRef(0);
  const [feedback, setFeedback] = useState<{ id: string; message: string } | null>(null);

  function changeQuery(value: string) {
    setQuery(value);
    attempt.current++;
    setFeedback(null);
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

  if (!segments.length) return <p className="transcript-search">No transcript for this meeting.</p>;

  // Capture literal matches so split preserves the original casing and punctuation.
  const literal = query.trim().replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
  const pattern = literal ? new RegExp("(" + literal + ")", "iu") : null;
  const results = segments.map((segment) => {
    const translations = Object.entries(segment.translations).filter(([, text]) =>
      text.trim() && (!pattern || pattern.test(text))
    );
    if (pattern && !translations.length && !pattern.test(segment.text)) return null;

    return (
      <article key={segment.id}>
        <header>
          <span>{elapsed(segment.start_time)}</span>
          {segment.speaker_id}
          <button type="button" onClick={() => copy(segment)}>Copy quote</button>
        </header>
        {feedback?.id === segment.id && <small role="status">{feedback.message}</small>}
        <p dir="auto">{highlight(segment.text, pattern)}</p>
        {translations.map(([language, text]) => (
          <p key={language} lang={language} dir="auto">
            <b>{language.toUpperCase()}</b> {highlight(text, pattern)}
          </p>
        ))}
      </article>
    );
  }).filter(Boolean);

  return (
    <div className="transcript-search">
      <div role="search">
        <input
          ref={input}
          aria-label="Search transcript and translations"
          placeholder="Search transcript and translations"
          value={query}
          onChange={(event) => changeQuery(event.target.value)}
        />
        {query && (
          <button type="button" onClick={() => { changeQuery(""); input.current?.focus(); }}>
            Clear
          </button>
        )}
      </div>
      <small role="status">
        {results.length
          ? results.length + (results.length === 1 ? " segment" : " segments") + (pattern ? " found" : "")
          : "No matches. Try a different phrase."}
      </small>
      {results}
    </div>
  );
}
