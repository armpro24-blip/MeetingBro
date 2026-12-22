import asyncio
from unittest import IsolatedAsyncioTestCase
from unittest.mock import Mock, patch

import numpy as np

from meetingbro.asr.base import ASRSegment
from meetingbro.audio.capture import AudioChunk
from meetingbro.audio.vad import SileroSpeechDetector, SpeechSpan
from meetingbro.session.manager import SessionConfig, SessionManager


class VadCommitTests(IsolatedAsyncioTestCase):
    async def stream_session(
        self, *, speech_seconds=2.25, text="Agenda.", confidence=0.95, duration=1, device="cpu",
        segment_start=0,
    ):
        # The source stays open until detection of the last silent block.
        observed = asyncio.Event()
        checkpoints = []
        blocks = [speech_seconds / 2, speech_seconds / 2, 0.3, 0.3, 0.75, 0.75]

        class Source:
            sample_rate = 16000

            async def stream(self):
                start = 0
                for i, seconds in enumerate(blocks):
                    frames = int(seconds * self.sample_rate)
                    samples = np.zeros(frames, dtype=np.float32)
                    if i < 2:
                        samples[:] = 0.03 * np.sin(np.arange(frames))
                    yield AudioChunk(samples=samples, sample_rate=self.sample_rate, start_time=start)
                    start += seconds
                await observed.wait()

        def detect(samples, sample_rate):
            checkpoints.append(storage.insert_segment.call_count)
            if len(checkpoints) == len(blocks):
                observed.set()
            return [SpeechSpan(0, len(samples))] if samples.any() else []

        asr = Mock()
        asr.transcribe.return_value = [ASRSegment(segment_start, segment_start + duration, text, "en", confidence)]
        notes = Mock(uses_offline_notes=True)
        notes.summarize.return_value = "Agenda"
        notes.finalize_meeting.return_value = {"final_summary": "Complete"}
        storage = Mock()
        manager = SessionManager(SessionConfig(
            Source(), asr, notes, None, storage, fast_preview_enabled=False, formal_asr_device=device,
            pre_vad_enabled=True, pre_vad_max_segment_seconds=4,
            pre_vad_trailing_silence_seconds=0.6, pre_vad_adaptive_trailing_silence_enabled=False,
            silence_commit_min_confidence=0.75, silence_commit_min_duration_seconds=0.8,
        ))
        self.addCleanup(manager._shutdown_executors)
        with patch.object(SileroSpeechDetector, "detect", side_effect=detect):
            await asyncio.wait_for(manager._run(), timeout=5)
        asr.transcribe.assert_called_once()
        self.assertEqual(len(asr.transcribe.call_args.args[0]), int(speech_seconds * 16000))
        self.assertEqual([seg.text for seg in manager._state.segments], [text])
        storage.insert_segment.assert_called_once()
        return checkpoints

    async def test_complete_sentence_commits_only_after_trailing_silence(self):
        for seconds in (2.25, 4):
            with self.subTest(speech_seconds=seconds):
                counts = await self.stream_session(speech_seconds=seconds, duration=0.8, confidence=0.75)
                self.assertEqual(counts, [0, 0, 0, 0, 1, 1])

    async def test_complete_candidate_waits_for_next_block_outside_confirmation_range(self):
        for case in (dict(confidence=0.74), dict(duration=0.79)):
            with self.subTest(case=case):
                self.assertEqual(await self.stream_session(**case), [0, 0, 0, 0, 0, 1])

    async def test_fragment_and_still_matchable_candidate_wait(self):
        for case in (dict(text="We agreed to"), dict(segment_start=1.85, duration=0.4)):
            with self.subTest(case=case):
                self.assertEqual(await self.stream_session(**case), [0] * 6)

    async def test_gpu_keeps_confirmation_behavior(self):
        self.assertEqual(await self.stream_session(device="cuda"), [0] * 6)

    async def test_final_partial_window_follows_held_sentence_even_when_repeated(self):
        for pause in (False, True):
            with self.subTest(pause=pause):
                await self.repeated_sentence(pause)

    async def repeated_sentence(self, pause):
        class Source:
            sample_rate = 16000

            async def stream(self):
                samples = (0.03 * np.sin(np.arange(32000))).astype(np.float32)
                yield AudioChunk(samples, self.sample_rate, 0)
                if pause:
                    yield AudioChunk(np.zeros_like(samples), self.sample_rate, 2)
                yield AudioChunk(samples[:8000], self.sample_rate, 4 if pause else 2)

        asr = Mock()
        asr.transcribe.side_effect = [
            [ASRSegment(0, 1, "Try again.", "en", 0.55 if pause else 0.95)],
            [ASRSegment(0, 0.5, "Try again.", "en", 0.95)],
        ]
        notes = Mock(uses_offline_notes=True)
        notes.summarize.return_value = "Agenda"
        notes.finalize_meeting.return_value = {"final_summary": "Complete"}
        manager = SessionManager(SessionConfig(
            Source(), asr, notes, None, Mock(), audio_source_name="sample", fast_preview_enabled=False,
            pre_vad_enabled=pause, pre_vad_adaptive_trailing_silence_enabled=False,
            asr_early_flush_enabled=False, asr_accumulation_seconds=2,
        ))
        self.addCleanup(manager._shutdown_executors)
        with patch.object(SileroSpeechDetector, "detect",
                          side_effect=lambda samples, rate: [SpeechSpan(0, len(samples))] if samples.any() else []):
            await asyncio.wait_for(manager._run(), timeout=5)
            events = [e.payload async for e in manager.events() if e.type == "transcript_segment"]
        start = 4 if pause else 2
        self.assertEqual(
            [(s["start_time"], s["end_time"], s["text"]) for s in events],
            [(0, 1, "Try again."), (start, start + 0.5, "Try again.")],
        )
