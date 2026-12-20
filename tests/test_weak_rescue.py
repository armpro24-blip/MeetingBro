import asyncio
from unittest import IsolatedAsyncioTestCase
from unittest.mock import Mock, patch

import numpy as np

from meetingbro.asr.base import ASRSegment
from meetingbro.audio.capture import AudioChunk
from meetingbro.audio.vad import SileroSpeechDetector, SpeechSpan
from meetingbro.session.manager import SessionConfig, SessionManager


class WeakRescueTests(IsolatedAsyncioTestCase):
    async def stream_session(self, detected):
        class Source:
            sample_rate = 16000

            async def stream(self):
                for i in range(len(detected)):
                    samples = (0.01 * np.sin(np.arange(8000))).astype(np.float32)
                    yield AudioChunk(samples=samples, sample_rate=self.sample_rate, start_time=i / 2)

        def transcribe(samples, sample_rate, **kwargs):
            duration = len(samples) / sample_rate
            text = 'We should check this again.'
            if duration > 2.5:
                text = 'We should check this again tomorrow.'
            return [ASRSegment(0, duration, text, 'en', 0.95)]

        asr = Mock()
        asr.transcribe.side_effect = transcribe
        notes = Mock(uses_offline_notes=True)
        notes.summarize.return_value = 'Agenda'
        notes.finalize_meeting.return_value = {'final_summary': 'Complete'}
        storage = Mock()
        manager = SessionManager(SessionConfig(
            Source(), asr, notes, None, storage, fast_preview_enabled=False,
            preview_asr_backend_name='shared', pre_vad_enabled=True,
        ))
        self.addCleanup(manager._shutdown_executors)
        spans = [[SpeechSpan(0, 8000)] if speech else [] for speech in detected]
        with patch.object(SileroSpeechDetector, 'detect', side_effect=spans):
            await asyncio.wait_for(manager._run(), timeout=5)
        return [(call.args[0].start_time, call.args[0].end_time, call.args[0].text)
                for call in storage.insert_segment.call_args_list]

    async def test_vad_buffered_audio_not_also_rescued(self):
        for blocks in (8, 16):
            with self.subTest(blocks=blocks):
                self.assertEqual(await self.stream_session([True] * blocks), [
                    (0, blocks / 2, 'We should check this again tomorrow.'),
                ])

    async def test_missed_audio_still_rescued_before_distinct_repetition(self):
        self.assertEqual(await self.stream_session([False] * 5 + [True] * 8), [
            (0, 2.5, 'We should check this again.'),
            (2.5, 6.5, 'We should check this again tomorrow.'),
        ])
