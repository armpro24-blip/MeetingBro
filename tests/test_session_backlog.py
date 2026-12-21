import asyncio
from unittest import IsolatedAsyncioTestCase
from unittest.mock import Mock

import numpy as np

from meetingbro.asr.base import ASRSegment
from meetingbro.audio.capture import AudioChunk
from meetingbro.session.manager import SessionConfig, SessionManager


class Burst:
    sample_rate = 16000

    async def stream(self):
        for i in range(7):
            yield AudioChunk(samples=0.03 * np.sin(np.arange(self.sample_rate, dtype=np.float32)),
                             sample_rate=self.sample_rate, start_time=i)


class SessionBacklogTests(IsolatedAsyncioTestCase):
    async def test_formal_times_stay_within_each_input_window(self):
        asr = Mock()
        asr.transcribe.side_effect = [
            [ASRSegment(0.25, 2.5, 'First topic.', 'en', 0.98)],
            [ASRSegment(1, 5, 'Second topic.', 'en', 0.98)],
            [ASRSegment(8, 9, 'Final topic.', 'en', 0.98)],
        ]
        storage = Mock()
        notes = Mock(uses_offline_notes=True)
        notes.summarize.return_value = 'Topics'
        notes.finalize_meeting.return_value = {'final_summary': 'Complete'}
        manager = SessionManager(SessionConfig(
            Burst(), asr, notes, None, storage, audio_chunk_seconds=1,
            audio_source_name='sample', asr_accumulation_seconds=3, asr_early_flush_enabled=False,
            asr_overlap_seconds=0.5, pre_vad_enabled=False, fast_preview_enabled=False,
        ))
        self.addCleanup(manager._shutdown_executors)
        await asyncio.wait_for(manager._run(), timeout=5)

        # Seven seconds: two three-second windows and a one-second final flush.
        expected = [('First topic.', 0.25, 2.5), ('Second topic.', 3.5, 6), ('Final topic.', 7, 7)]
        saved = [call.args[0] for call in storage.insert_segment.call_args_list]
        events = [e.payload async for e in manager.events() if e.type == 'transcript_segment']
        self.assertCountEqual([(s.text, s.start_time, s.end_time) for s in saved], expected)
        self.assertCountEqual([(e['text'], e['start_time'], e['end_time']) for e in events], expected)

    async def test_end_marker_does_not_evict_audio(self):
        for capacity, lost in [(7, 0), (6, 1)]:
            with self.subTest(capacity=capacity):
                asr = Mock()
                asr.transcribe.return_value = []
                manager = SessionManager(SessionConfig(
                    Burst(), asr, Mock(), None, Mock(), audio_chunk_seconds=1,
                    audio_input_queue_max_seconds=capacity, fast_preview_enabled=False,
                    asr_accumulation_seconds=1, pre_vad_enabled=False, asr_retry_enabled=False,
                ))
                self.addCleanup(manager._shutdown_executors)
                await asyncio.wait_for(manager._run(), timeout=5)
                self.assertEqual(manager._state.audio_input_queue_drop_total, lost)
                self.assertEqual(asr.transcribe.call_count, capacity)
                self.assertEqual(manager._state.audio_input_backlog_seconds, 0)

    async def test_balanced_defers_rolling_until_audio_recovers(self):
        # Compress cadence to one second; queue a burst just below the drop limit.
        asr = Mock()
        asr.transcribe.side_effect = [
            [ASRSegment(start_time=0, end_time=1, text=f'Agenda item {i}.',
                        language='en', confidence=0.98)]
            for i in range(7)
        ]
        notes = Mock(uses_offline_notes=True)
        notes.summarize.return_value = 'Agenda update'
        notes.finalize_meeting.return_value = {'final_summary': 'Complete'}
        storage = Mock()
        manager = SessionManager(SessionConfig(
            Burst(), asr, notes, None, storage, audio_chunk_seconds=1,
            asr_accumulation_seconds=1, pre_vad_enabled=False, rolling_interval_seconds=1,
        ))
        self.addCleanup(manager._shutdown_executors)
        state = manager._state
        rolling = []
        emit = manager._emit_rolling

        async def record(**kwargs):
            rolling.append(state.audio_input_backlog_seconds)
            await emit(**kwargs)

        manager._emit_rolling = record
        await asyncio.wait_for(manager._run(), timeout=5)
        self.assertEqual(state.audio_input_queue_drop_total, 0)
        self.assertEqual(state.audio_input_backlog_seconds, 0)
        self.assertEqual(state.resource_pressure_level, 'normal')
        self.assertEqual(asr.transcribe.call_count, 7)
        snapshots = [c.args[0] for c in storage.insert_snapshot.call_args_list]
        final, = [s for s in snapshots if s.summary_type == 'final_summary']
        self.assertEqual(final.content, 'Complete')
        self.assertEqual(len(final.source_segment_ids), 7)
        self.assertTrue(any(s.summary_type == 'rolling_summary' for s in snapshots))
        self.assertLess(max(rolling), 3, rolling)
