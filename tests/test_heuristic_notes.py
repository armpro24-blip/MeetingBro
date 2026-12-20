from datetime import datetime, timezone
from unittest import TestCase

from meetingbro.schemas import TranscriptSegment
from meetingbro.summarization import HeuristicSummarizer


def transcript(*texts):
    return [
        TranscriptSegment(
            id=str(i), meeting_id="test", start_time=i * 5, end_time=i * 5 + 4,
            text=text, original_language="unknown", speaker_id="Speaker_2",
            confidence=1, created_at=datetime.now(timezone.utc),
        )
        for i, text in enumerate(texts)
    ]


class OfflineNotesTests(TestCase):
    def test_mixed_meeting(self):
        segments = transcript(
            "The pilot went well. We agreed to expand the pilot.",
            "Wir haben entschieden, Berlin zu wählen. Ich schicke morgen den Entwurf.",
            "我们决定周一上线。我负责更新文档。",
            "I'll send the budget by Friday.",
        )
        summarizer = HeuristicSummarizer()
        result = summarizer.finalize_meeting(segments, language="en")
        notes = result["final_summary"]
        self.assertEqual(result, {"final_summary": notes, "chapters": [], "action_items": []})
        self.assertEqual(notes, summarizer.summarize(segments, kind="final_summary", language="en"))
        decisions, actions = notes.split("## Possible follow-ups")
        self.assertIn("## Possible decisions", decisions)
        self.assertIn("[0.0-4.0] We agreed to expand the pilot.", decisions)
        self.assertIn("[5.0-9.0] Wir haben entschieden, Berlin zu wählen.", decisions)
        self.assertIn("[10.0-14.0] 我们决定周一上线。", decisions)
        self.assertIn("[5.0-9.0] Ich schicke morgen den Entwurf.", actions)
        self.assertIn("[10.0-14.0] 我负责更新文档。", actions)
        self.assertIn("[15.0-19.0] I'll send the budget by Friday.", actions)
        self.assertNotIn("Speaker_2", notes)

    def test_not_commitments(self):
        for text in (
            "We agreed to launch?", "Did we decide to launch", "I will not send it.",
            "We decided to cancel the launch.", "I'll send it if approved.",
            "Wir haben nicht entschieden.", "Ich schicke keine Rechnung.",
            "Wir haben beschlossen, den Termin abzusagen.", "Ich übernehme das?",
            "我们决定周五发布吗", "我们还没决定。", "我负责的任务已取消。",
            "我们会议还有十分钟。", "我来自上海。", "Ich werde nächstes Jahr 30.",
            "我会不会发邮件？", "We agreed to wait. Scratch that.",
        ):
            with self.subTest(text=text):
                notes = HeuristicSummarizer().finalize_meeting(transcript(text), language="en")
                self.assertNotIn("## Possible", notes["final_summary"])

    def test_retraction_across_segments(self):
        for correction in (
            "Actually, cancel that.", "Actually, no.", "Doch nicht.",
            "Ich sage den Versand ab.", "算了，取消。", "?",
        ):
            notes = HeuristicSummarizer().finalize_meeting(
                transcript("I'll send the invite.", correction), language="en"
            )["final_summary"]
            self.assertNotIn("## Possible", notes)
            self.assertIn(correction, notes)

    def test_quality_and_future_tense(self):
        segments = transcript("Ich werde die Mail senden.", "我会明天更新报告。", "We decided to ship.")
        segments[-1].quality = "uncertain"
        notes = HeuristicSummarizer().finalize_meeting(segments, language="en")["final_summary"]
        actions, context = notes.split("## Discussion excerpts")
        self.assertIn("Ich werde die Mail senden.", actions)
        self.assertIn("我会明天更新报告。", actions)
        self.assertNotIn("## Possible decisions", notes)
        self.assertIn("We decided to ship.", context)

    def test_long_and_repetitive(self):
        segments = transcript(
            "We decided to use green.", *(["Budget review."] * 5000),
            "成本" * 20000, "我负责测试。", "我负责测试。",
        )
        notes = HeuristicSummarizer().finalize_meeting(segments, language="zh")["final_summary"]
        self.assertLess(len(notes), 500)
        self.assertIn("可能的决策", notes)
        self.assertIn("We decided to use green.", notes)
        self.assertIn("可能的跟进事项", notes)
        self.assertEqual(notes.count("我负责测试。"), 1)

    def test_budget_and_empty(self):
        summarize = HeuristicSummarizer(max_final_sentences=2).summarize
        self.assertEqual(summarize(transcript(" "), kind="final_summary", language="de"), "")
        segments = transcript(*(f"Ich prüfe Ticket {i}." for i in range(10)))
        notes = summarize(segments, kind="final_summary", language="de")
        self.assertIn("Mögliche nächste Schritte", notes)
        self.assertEqual(notes.count("Ich prüfe"), 2)
