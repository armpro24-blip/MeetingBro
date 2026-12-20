import { createRoot } from "react-dom/client";
import { TranscriptSearch } from "./components/TranscriptSearch";
import type { TranscriptSegment } from "./types";
import "./demo.css";

function line(start: number, speaker: string, en: string, de: string, zh: string,
              language: "en" | "de" | "zh"): TranscriptSegment {
  const versions = { en, de, zh };
  const { [language]: text, ...translations } = versions;
  return {
    id: String(start), meeting_id: "example", start_time: start, end_time: start + 6,
    text, original_language: language, speaker_id: speaker, translations,
    created_at: new Date(start * 1000).toISOString(), confidence: 1,
  };
}

const meeting = [
  line(4, "Maya", "Are we still shipping the beta on Friday?",
    "Veröffentlichen wir die Beta noch am Freitag?", "我们还打算周五发布测试版吗？", "en"),
  line(13, "Jonas", "The Android update still loses offline notes.",
    "Beim Android-Update gehen Offline-Notizen immer noch verloren.", "安卓更新还是会丢失离线笔记。", "de"),
  line(28, "Lin", "Let's move the beta to Monday. I'll test the fix on Friday.",
    "Verschieben wir die Beta auf Montag. Ich teste die Korrektur am Freitag.",
    "测试版推迟到周一吧。周五我来验证修复结果。", "zh"),
  line(41, "Maya", "Agreed. Monday at 10:00 Berlin time, if the notes survive the update.",
    "Einverstanden. Montag um 10 Uhr Berliner Zeit, wenn die Notizen das Update überstehen.",
    "同意。只要更新后笔记还在，就定在柏林时间周一上午十点。", "en"),
  line(55, "Jonas", "I'll email the testers as soon as Lin confirms.",
    "Ich schreibe den Testern, sobald Lin das bestätigt.", "Lin 确认后，我就给测试人员发邮件。", "de"),
];

createRoot(document.getElementById("root")!).render(
  <>
    <header><b><span>MB</span> MeetingBro</b><small>Offline demo · Fictional meeting</small></header>
    <div className="review">
      <aside>
        <small>Product team / Beta release</small>
        <h1>Did we agree on Friday?</h1>
        <p>Search for <b>Friday</b>, <b>Montag</b> or <b>周一</b>. Find the change of plan across three languages and copy the original words.</p>
        <div className="decision"><small>Decision · 00:41</small>
          <h2>Monday, 10:00 Berlin time</h2>
          <p>Lin checks on Friday that the update keeps offline notes intact. Jonas contacts testers after confirmation.</p>
        </div>
        <footer>Sample text and translations. No microphone, model or account needed.</footer>
      </aside>
      <section className="reader"><h2>Transcript</h2><TranscriptSearch segments={meeting} /></section>
    </div>
  </>,
);
