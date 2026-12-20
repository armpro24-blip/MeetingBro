from datetime import datetime, timezone
from unittest import IsolatedAsyncioTestCase
from unittest.mock import Mock

from meetingbro.schemas import TranscriptSegment
from meetingbro.session.manager import SessionConfig, SessionManager
from meetingbro.summarization.heuristic import HeuristicSummarizer
from meetingbro.summarization.llm import LLMSummarizer


class SummaryRefreshTests(IsolatedAsyncioTestCase):
    def setUp(self):
        # Bypass provider/environment discovery, but exercise real prompt and fallback paths.
        self.llm = LLMSummarizer.__new__(LLMSummarizer)
        self.llm._fallback = HeuristicSummarizer()
        self.llm._compatible_client = Mock()
        self.chat = self.llm._compatible_client.chat
        self.chat.return_value = "Ada ships Friday."
        self.storage = Mock()
        self.cfg = SessionConfig(None, None, self.llm, None, self.storage)
        self.manager = SessionManager(self.cfg)
        self.addCleanup(self.manager._shutdown_executors)
        self.state = self.manager._state
        self.state.elapsed_seconds = 180
        self.state.latest_meeting_memory = "Ada ships Friday."
        self.state.segments = [
            TranscriptSegment(
                id=str(i), meeting_id=self.manager.meeting_id, start_time=i, end_time=i + 1,
                text="Ship Friday.", original_language="en", speaker_id="Ada",
                confidence=1, created_at=datetime.now(timezone.utc),
            )
            for i in range(3)
        ]

    async def test_only_unchanged_automatic_refreshes_are_skipped(self):
        for _ in range(2):
            await self.manager._maybe_emit_cumulative()
            await self.manager._maybe_emit_refined_transcript()
            self.state.elapsed_seconds += 180
        self.assertEqual(self.chat.call_count, 2)
        self.assertEqual(self.storage.insert_snapshot.call_count, 2)

        self.state.latest_meeting_memory = "Bob to ship Monday."
        await self.manager._maybe_emit_cumulative()
        self.assertIn("Bob to ship Monday.", self.chat.call_args.kwargs["user"])
        self.state.preview_unconfirmed_last_text = "Changed date"
        await self.manager._maybe_emit_refined_transcript()
        self.assertIn("Changed date", self.chat.call_args.kwargs["user"])
        await self.manager.request_summary("refined_transcript")
        self.assertEqual(self.chat.call_count, 5)

    async def test_same_length_edits_and_settings_are_live_inputs(self):
        await self.manager._maybe_emit_refined_transcript()
        last = self.state.segments[-1]
        for target, field, value in (
            (last, "speaker_id", "Bob"),
            (last, "text", "Ship Monday."),
            (self.cfg, "vocabulary_hint", "Acme"),
            (self.cfg, "summary_language", "de"),
        ):
            self.state.elapsed_seconds += 180
            setattr(target, field, value)
            before = self.chat.call_count
            await self.manager._maybe_emit_refined_transcript()
            self.assertEqual(self.chat.call_count, before + 1, field)
        self.assertIn("Ship Monday.", self.chat.call_args.kwargs["user"])
        self.assertIn("Acme", self.chat.call_args.kwargs["user"])
        self.assertIn("German", self.chat.call_args.kwargs["system"])

    async def test_force_failure_invalidates_prior_success_even_if_error_was_cleared(self):
        self.chat.side_effect = ["first", RuntimeError("offline"), "", "recovered"]
        await self.manager._maybe_emit_refined_transcript()
        # A concurrent success can clear the error before the fallback is recorded.
        self.storage.insert_snapshot.side_effect = lambda _: setattr(self.llm, "last_error", None)
        await self.manager.request_summary("refined_transcript")
        for _ in range(3):
            self.state.elapsed_seconds += 180
            await self.manager._maybe_emit_refined_transcript()
        self.assertEqual(self.chat.call_count, 4)
        self.assertEqual(self.storage.insert_snapshot.call_args.args[0].content, "recovered")
