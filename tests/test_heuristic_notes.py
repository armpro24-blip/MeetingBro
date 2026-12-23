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
    def test_german_date_decisions_without_owner(self):
        for date in ("14. Mai", "1. März", "31. Dezember"):
            with self.subTest(date=date):
                decision = f"Wir haben beschlossen, am {date} 50 kg zu liefern."
                segments = transcript(f"Stand 2. {decision} Danach folgt die Prüfung.")
                segments[0].speaker_id = None
                result = HeuristicSummarizer().finalize_meeting(segments, language="de")
                self.assertEqual(result["action_items"], [])
                self.assertEqual(result["final_summary"], (
                    f"## Mögliche Entscheidungen\n- [0.0-4.0] {decision}\n\n"
                    "## Gesprächsauszüge\n- [0.0-4.0] Stand 2.\n- [0.0-4.0] Danach folgt die Prüfung."
                ))

    def test_punctuated_replay_without_speaker_labels(self):
        head = "for next quarter, and say agreed said Alice Wildreff to updated budget and Bob will review"
        tail = "the hiring plan, and said Arish."
        segments = transcript(head, tail)
        segments[0].speaker_id = segments[1].speaker_id = None
        segments[1].start_time = segments[0].end_time
        result = HeuristicSummarizer().finalize_meeting(segments, language="en")
        self.assertEqual(result["action_items"], [])
        self.assertEqual(result["final_summary"], f"## Possible follow-ups\n- [0.0-9.0] {head} {tail}")

    def test_split_follow_up_evidence(self):
        for head, tail, separator in (
            ("Next, Bob will review", "the hiring plan and said Arish", " "),
            ("We will prepare", "our estimate, noted the chair.", " "),
            ("I'll send", "our updated schedule.", " "),
            ("I will send", "the correction.", " "),
            ("Ich prüfe", "den neuen Entwurf.", " "),
            ("我会更新", "项目报告。", ""),
        ):
            with self.subTest(head=head):
                segments = transcript("Intro. " + head, tail + "\nMore context.")
                result = HeuristicSummarizer(max_final_sentences=1).finalize_meeting(
                    segments, language="en"
                )
                self.assertEqual(result["action_items"], [])
                self.assertEqual(result["final_summary"],
                                 f"## Possible follow-ups\n- [0.0-9.0] {head}{separator}{tail}")
                self.assertEqual(segments[0].text, "Intro. " + head)

    def test_unrelated_or_doubtful_continuation(self):
        for head, tail in (
            ("I will send", "the weather is fine."),
            ("I'll review", "the report if approved."),
            ("Maybe Sam will check", "the draft."),
            ("Ich schicke", "die Sitzung ist vorbei."),
            ("Ich prüfe", "den Bericht nicht."),
            ("我会更新", "天气很好。"),
            ("我会更新", "报告吗？"),
            ("I will send", "Actually, no."),
            ("I doubt Sam will review", "the plan."),
            ("I will send", "the agenda instead."),
            ("I will send", "the agenda, and Sam left."),
            ("We will prepare", "the estimate, and said not today."),
            ("We will prepare", "the estimate, and added cancel that."),
            ("We will prepare", "the estimate, noted the chair?"),
        ):
            with self.subTest(tail=tail):
                notes = HeuristicSummarizer().finalize_meeting(
                    transcript(head, tail), language="en"
                )["final_summary"]
                self.assertNotIn("## Possible", notes)
                self.assertIn(f"[0.0-4.0] {head}", notes)
                self.assertIn(f"[5.0-9.0] {tail}", notes)

    def test_split_follow_up_boundaries_and_withdrawal(self):
        for change in ("speaker", "pause", "quality", "Scratch that.", "Correction: next week."):
            with self.subTest(change=change):
                segments = transcript("We will prepare", "the agenda.")
                if change == "speaker":
                    segments[1].speaker_id = "Speaker_3"
                elif change == "pause":
                    segments[1].start_time = 8
                elif change == "quality":
                    segments[1].quality = "low"
                else:
                    segments = transcript("We will prepare", "the agenda.", change)
                notes = HeuristicSummarizer().finalize_meeting(segments, language="en")["final_summary"]
                self.assertNotIn("## Possible", notes)
                if len(segments) == 3:
                    self.assertIn("[0.0-9.0] We will prepare the agenda.", notes)
                else:
                    self.assertNotIn("[0.0-9.0]", notes)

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
