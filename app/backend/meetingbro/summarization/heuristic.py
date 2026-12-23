from __future__ import annotations

import re
from collections import Counter
from typing import Iterator, NamedTuple, Sequence

from ..schemas import LanguageCode, TranscriptSegment
from .base import Summarizer, SummaryKind


_SENTENCE_SPLIT = re.compile(r"(?<=[.!?。！？])\s+|\n+")
_WORD_RE = re.compile(r"[A-Za-z\u00C0-\u024F\u4E00-\u9FFF]+")
_STOPWORDS = {
    "en": {
        "the","a","an","and","or","but","is","are","was","were","be","been","being",
        "to","of","in","on","for","with","at","by","it","this","that","these","those",
        "i","you","he","she","we","they","me","him","her","us","them","my","your","our","their",
        "so","as","if","then","than","not","no","yes","do","does","did","have","has","had",
        "can","could","would","should","may","might","will","shall","just","also",
    },
    "de": {
        "der","die","das","und","oder","aber","ist","sind","war","waren","sei","sein",
        "zu","von","in","auf","mit","bei","für","im","am","ein","eine","einen","einer","eines",
        "nicht","auch","nur","schon","noch","mehr","als","wie","wenn","dann",
        "ich","du","er","sie","es","wir","ihr","mein","dein","unser","euer",
    },
    "zh": set(),  # CJK stopword filtering is out of scope for MVP heuristic
}


def _content_words(text: str, language: LanguageCode) -> list[str]:
    tokens = [t.lower() for t in _WORD_RE.findall(text)]
    stop = _STOPWORDS.get(language, set())
    return [t for t in tokens if t not in stop and len(t) > 1]


def _split_sentences(text: str) -> list[str]:
    parts = [p.strip() for p in _SENTENCE_SPLIT.split(text) if p and p.strip()]
    return parts


def _score_sentence(sentence: str, keyword_weights: dict[str, float], language: LanguageCode) -> float:
    words = _content_words(sentence, language)
    if not words:
        return 0.0
    return sum(keyword_weights.get(w, 0.0) for w in words) / (1.0 + 0.02 * len(words))


def _extractive(text: str, language: LanguageCode, max_sentences: int) -> str:
    sentences = _split_sentences(text)
    if not sentences:
        return ""
    if len(sentences) <= max_sentences:
        return " ".join(sentences)

    word_counts = Counter()
    for s in sentences:
        word_counts.update(_content_words(s, language))
    if not word_counts:
        return " ".join(sentences[:max_sentences])

    top_n = max(5, max_sentences * 4)
    top_keywords = dict(word_counts.most_common(top_n))

    scored = [
        (i, s, _score_sentence(s, top_keywords, language))
        for i, s in enumerate(sentences)
    ]
    chosen = sorted(scored, key=lambda t: t[2], reverse=True)[:max_sentences]
    chosen.sort(key=lambda t: t[0])
    return " ".join(s for _, s, _ in chosen)


def _keywords(text: str, language: LanguageCode, k: int = 6) -> list[str]:
    counts = Counter(_content_words(text, language))
    return [w for w, _ in counts.most_common(k)]


def _bullet_lines(items: list[str], *, fallback: str = "None yet") -> list[str]:
    if not items:
        return [f"- {fallback}"]
    return [f"- {item}" for item in items if item]


_NOTE_HEADINGS = {
    "en": ("Possible decisions", "Possible follow-ups", "Discussion excerpts"),
    "de": ("Mögliche Entscheidungen", "Mögliche nächste Schritte", "Gesprächsauszüge"),
    "zh": ("可能的决策", "可能的跟进事项", "讨论摘录"),
}
# Keep German ordinal dates intact; mirror HistoryModal.sentences for source links.
_NOTE_BREAK = re.compile(
    r"(?<=[.!?])"
    r"(?!(?:(?<=\b[1-9]\.)|(?<=\b(?:0[1-9]|[12][0-9]|3[01])\.))[^\S\r\n]+"
    r"(?:Januar|Februar|März|April|Mai|Juni|Juli|August|September|Oktober|November|Dezember)\b)"
    r"\s+|(?<=[。！？])|\n+",
    re.I,
)
_DECISION = re.compile(
    r"(?:we(?:['’]ve| have)? (?:decided|agreed|approved|chose)|decision:)\s+"
    r"|(?:wir haben (?:uns )?(?:beschlossen|entschieden|geeinigt)\b|beschluss:)[,: ]+"
    r"|(?:我们|大家)(?:一致|已经)?(?:决定|同意|确定)|决定[：:]",
    re.I,
)
_EN_VERB = (
    r"(?:send|share|prepare|review|check|update|draft|schedule|"
    r"take care of|contact|write|finish|test|fix|deliver|call|handle)"
)
_DE_HEAD = r"ich (?:schicke|sende|prüfe|übernehme|kümmere mich|erstelle|aktualisiere)"
_ZH_VERB = r"(?:整理|发|检查|准备|更新|跟进|联系|确认|安排|修复|提交|完成|测试|处理|提供|写|分享|负责)"
_FOLLOW_UP = re.compile(
    rf"(?:i|we)(?:['’]ll| will) (?:{_EN_VERB}|follow up)\b"
    rf"|{_DE_HEAD}\b"
    r"|ich werde .*(?:schicken|senden|prüfen|erstellen|übernehmen|vorbereiten|"
    r"aktualisieren|klären|anrufen|testen|liefern|teilen|schreiben)\b"
    r"|(?:action item|todo|aufgabe):\s+"
    rf"|我们?(?:负责|(?:来|会|将).{{0,16}}{_ZH_VERB})|待办[：:]",
    re.I,
)
_DOUBTFUL = re.compile(
    r"[?？]|\b(?:no|not|never|if|unless|maybe|might|could|would|should|but|whether|"
    r"nicht|nie|kein\w*|wenn|falls|vielleicht|aber|doch|ob|würde\w*)\b|n['’]t\b"
    r"|不|没|未|吗|呢|是否|如果|可能|也许|但是|要是|能否|的话|吧|暂缓|别",
    re.I,
)
_RETRACTION = re.compile(
    r"\b(?:cancel\w*|retract\w*|revok\w*|scratch that|never mind|forget that|"
    r"abgesagt|abzusagen|absagen|sagen? .{0,100} ab|stornier\w*|zurückgezogen|doch nicht|"
    r"vergiss das|actually,? no|on second thought|called off|call off)\b"
    r"|取消|撤回|作废|算了|不用了|先别|改主意|^(?:(?:correction|korrektur)\b|更正)",
    re.I,
)
_OPEN_ACTION = re.compile(
    rf"(?P<en>\b(?:(?-i:[A-Z][a-z]+)|I|we)(?:['’]ll| will) {_EN_VERB})$"
    rf"|^(?P<de>{_DE_HEAD})$"
    rf"|^(?P<zh>我们?(?:负责|(?:来|会|将)(?:发送|{_ZH_VERB})))$",
    re.I,
)
_OBJECT = {
    # Keep trailing reporting phrases verbatim, not arbitrary comma-separated subjects.
    "en": re.compile(
        r"(?:the|an?|our|your|my|this|that|these|those) [a-z][\w '-]*"
        r"(?:,\s+(?:and\s+)?(?:said|added|noted|reported|explained)\s+[\w '-]+)?[.!]?$"
    ),
    "de": re.compile(r"(?:de[rmns]|die|das|ein\w*|unser\w*|mein\w*) [A-Za-zÄÖÜäöü][\w -]*[.!]?$"),
    "zh": re.compile(r"[\u4e00-\u9fff]{0,12}(?:报告|计划|文档|文件|邮件|清单|数据|方案|预算|记录|材料|代码|合同)。?$"),
}
_NEW_CLAUSE = re.compile(
    r"\b(?:is|are|was|were|will|has|have|can|ist|sind|war|waren|hat|haben|wird|werden)\b"
    r"|\b(?:instead|rather|stattdessen)\b"
    r"|[是有很]|我们?|他们?|大家",
    re.I,
)


def _note_quotes(
    segments: Sequence[TranscriptSegment],
) -> Iterator[tuple[TranscriptSegment, TranscriptSegment, str, bool]]:
    # Only the last and first quotes of adjacent segments can form a pair.
    pending = None
    for i in reversed(range(len(segments))):
        left = segments[i]
        for head in reversed(_NOTE_BREAK.split(left.text)):
            head = head.strip()
            if not head:
                continue
            match = _OPEN_ACTION.search(head) if len(head) <= 200 else None
            if pending:
                j, tail, incomplete = pending
                right = segments[j]
                if (match and match.lastgroup and j == i + 1 and len(head) + len(tail) < 200
                        and left.quality == right.quality == "ok"
                        and left.speaker_id == right.speaker_id
                        and 0 <= right.start_time - left.end_time <= 1
                        and _OBJECT[match.lastgroup].fullmatch(tail)
                        and not _NEW_CLAUSE.search(tail)
                        and not re.search(r"\b(?:doubt|wonder|hope|suppose|perhaps)\b", head, re.I)
                        and not _DOUBTFUL.search(head + " " + tail)
                        and not _RETRACTION.search(head + " " + tail)):
                    separator = "" if match.lastgroup == "zh" else " "
                    yield left, right, head + separator + tail, False
                    pending = None
                    continue
                yield right, right, tail, incomplete
            pending = (i, head, bool(match))
    if pending:
        j, tail, incomplete = pending
        yield segments[j], segments[j], tail, incomplete


class NoteQuote(NamedTuple):
    start: float
    end: float
    text: str
    category: int


def note_candidates(segments: Sequence[TranscriptSegment], limit: int) -> list[NoteQuote]:
    decisions: list[NoteQuote] = []
    actions: list[NoteQuote] = []
    discussion: list[NoteQuote] = []
    seen: set[str] = set()
    retracted = False
    for first, last, quote, incomplete in _note_quotes(segments):
        withdrawn = quote.startswith(("?", "？")) or bool(_RETRACTION.search(quote))
        blocked = retracted or withdrawn or incomplete
        retracted = withdrawn
        key = quote.casefold().rstrip(".。!")
        if key in seen:
            continue
        seen.add(key)
        group = discussion
        if (not blocked and first.quality == "ok" and len(quote) <= 200
                and not _DOUBTFUL.search(quote)):
            if _DECISION.match(quote):
                group = decisions
            elif first is not last or _FOLLOW_UP.match(quote):
                group = actions
        if len(group) < limit:
            excerpt = quote if len(quote) <= 200 else quote[:200] + "…"
            category = 0 if group is decisions else 1 if group is actions else 2
            group.append(NoteQuote(first.start_time, last.end_time, excerpt, category))

    # Share the sentence budget between signals before filling with context.
    decision_count = min(len(decisions), max((limit + 1) // 2, limit - len(actions)))
    actions = actions[:limit - decision_count]
    groups = (decisions[:decision_count], actions, discussion[:limit - decision_count - len(actions)])
    return [quote for group in groups for quote in reversed(group)]


def render_notes(quotes: Sequence[NoteQuote], language: LanguageCode) -> str:
    sections = []
    for category, title in enumerate(_NOTE_HEADINGS[language]):
        lines = [f"- [{q.start:.1f}-{q.end:.1f}] {q.text}" for q in quotes if q.category == category]
        if lines:
            sections.append("\n".join([f"## {title}", *lines]))
    return "\n\n".join(sections)


def _final_notes(segments: Sequence[TranscriptSegment], language: LanguageCode, limit: int) -> str:
    return render_notes(note_candidates(segments, limit), language)


class HeuristicSummarizer(Summarizer):
    """Transcript-driven extractive summarizer.

    Quality is bounded by its extractive nature. It is NOT demo content — every
    word in the output is derived from the transcript segments passed in. The
    ``LLMSummarizer`` drop-in replaces this with a provider-backed
    summarizer when API keys are available.
    """

    def __init__(
        self,
        *,
        max_rolling_sentences: int = 3,
        max_cumulative_sentences: int = 5,
        max_final_sentences: int = 10,
    ) -> None:
        self._rolling = max_rolling_sentences
        self._cumulative = max_cumulative_sentences
        self._final = max_final_sentences

    def summarize(
        self,
        segments: Sequence[TranscriptSegment],
        *,
        kind: SummaryKind,
        language: LanguageCode,
        previous_summary: str | None = None,
        vocabulary: str | None = None,
    ) -> str:
        if kind == "final_summary":
            notes = _final_notes(segments, language, self._final)
            if notes and previous_summary:
                notes += f"\n(Compressed meeting memory: {previous_summary[:240]})"
            return notes

        if not segments:
            return ""

        transcript_text = " ".join(s.text.strip() for s in segments if s.text.strip())
        if not transcript_text:
            return ""

        if kind == "refined_transcript":
            lines = [
                f"- [{s.start_time:.1f}-{s.end_time:.1f}] {s.text.strip()}"
                for s in segments
                if s.text.strip()
            ]
            return "\n".join([
                "## Clean Conversation",
                *(lines or ["- None yet"]),
                "",
                "## Uncertain / Conflicts",
                "- Not evaluated in heuristic mode",
            ])

        if kind == "rolling_summary":
            max_s = self._rolling
            label = "Recent discussion"
        elif kind == "meeting_memory":
            max_s = self._cumulative
            label = "## Topics"
        else:
            max_s = self._cumulative
            label = "Meeting so far"

        # Guess a language for stopword handling. We use the majority-vote from
        # segments rather than the requested output language, because the
        # heuristic operates on the original transcript text.
        lang_counts = Counter(
            s.original_language for s in segments if s.original_language in _STOPWORDS
        )
        heur_lang: LanguageCode = (
            lang_counts.most_common(1)[0][0] if lang_counts else language
        )  # type: ignore[assignment]

        body = _extractive(transcript_text, heur_lang, max_s)
        keywords = _keywords(transcript_text, heur_lang, k=6)
        keyword_line = ", ".join(keywords) if keywords else ""

        if kind == "meeting_memory":
            parts = [
                f"## Topics\n- {body}" if body else "## Topics",
                "## Decisions",
                "## Action Items",
                "## Open Questions",
                "## Important Facts",
            ]
        elif kind == "cumulative_meeting_summary":
            state_lines = _bullet_lines([body] if body else [])
            decision_lines = _bullet_lines([])
            action_lines = _bullet_lines([f"Key terms: {keyword_line}"] if keyword_line else [])
            open_question_lines = _bullet_lines([])
            parts = [
                "## Meeting State",
                *state_lines,
                "",
                "## Decisions",
                *decision_lines,
                "",
                "## Action Items",
                *action_lines,
                "",
                "## Open Questions",
                *open_question_lines,
            ]
        else:
            parts = [f"{label}: {body}" if body else label]
        if keyword_line:
            if kind == "meeting_memory":
                parts.append(f"- Key terms: {keyword_line}")
            elif kind not in {"cumulative_meeting_summary"}:
                parts.append(f"Key terms: {keyword_line}")
        if kind == "cumulative_meeting_summary" and previous_summary:
            parts.append(f"(Compressed meeting memory: {previous_summary[:240]})")
        return "\n".join(parts)

    def finalize_meeting(
        self,
        segments: Sequence[TranscriptSegment],
        *,
        language: LanguageCode,
        vocabulary: str | None = None,
        meeting_memory: str | None = None,
    ) -> dict:
        del meeting_memory
        return {
            "chapters": [],
            "action_items": [],
            "final_summary": self.summarize(segments, kind="final_summary", language=language, vocabulary=vocabulary),
        }
