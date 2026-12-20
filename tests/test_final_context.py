from datetime import datetime, timezone
from unittest import IsolatedAsyncioTestCase
from unittest.mock import Mock, patch

from meetingbro.schemas import TranscriptSegment
from meetingbro.session.manager import SessionConfig, SessionManager
from meetingbro.summarization.heuristic import HeuristicSummarizer
from meetingbro.summarization.llm import LLMSummarizer


class FinalContextTests(IsolatedAsyncioTestCase):
    def setUp(self):
        with patch.dict("os.environ", MEETINGBRO_LLM_PROVIDER="offline"):
            self.llm = LLMSummarizer()

    async def finalize(self, summarizer):
        storage = Mock()
        manager = SessionManager(SessionConfig(None, None, summarizer, None, storage))
        self.addCleanup(manager._shutdown_executors)
        manager._state.elapsed_seconds = 600
        manager._state.latest_meeting_memory = "Compressed context."
        manager._state.segments = [
            TranscriptSegment(
                id=str(start), meeting_id=manager.meeting_id, start_time=start,
                end_time=start + 4, text=text, original_language="en",
                speaker_id="Speaker_1", confidence=1, created_at=datetime.now(timezone.utc),
            )
            for start, text in (
                (590, "We decided to ship Friday."),
                (10, "We decided to use blue."),
            )
        ]
        await manager._emit_final()
        return {s.summary_type: s for (s,), _ in storage.insert_snapshot.call_args_list}

    async def test_offline_final_uses_chronological_full_meeting(self):
        for summarizer in (HeuristicSummarizer(), self.llm):
            with self.subTest(summarizer=summarizer):
                snapshots = await self.finalize(summarizer)
                notes = snapshots["final_summary"].content
                self.assertIn("We decided to use blue.", notes)
                self.assertLess(notes.index("use blue"), notes.index("ship Friday"))
                self.assertEqual(len(snapshots), 3)
                for snapshot in snapshots.values():
                    self.assertEqual(snapshot.source_segment_ids, ["10", "590"])

    async def test_provider_gets_only_memory_and_tail(self):
        client = self.llm._compatible_client = Mock()
        client.chat.return_value = '{"final_summary":"Done","chapters":[],"action_items":[]}'
        snapshots = await self.finalize(self.llm)
        prompt = client.chat.call_args.kwargs["user"]
        self.assertIn("Compressed context.", prompt)
        self.assertIn("ship Friday", prompt)
        self.assertNotIn("use blue", prompt)
        self.assertEqual(len(snapshots), 3)
        for snapshot in snapshots.values():
            self.assertEqual(snapshot.source_segment_ids, ["590"])
