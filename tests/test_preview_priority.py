import asyncio
import threading
from unittest import IsolatedAsyncioTestCase
from unittest.mock import Mock, patch

import numpy as np

from meetingbro.asr.base import ASRSegment
from meetingbro.audio.capture import AudioChunk
from meetingbro.audio.vad import SpeechSpan
from meetingbro.session.manager import SessionConfig, SessionManager


class PreviewPriorityTests(IsolatedAsyncioTestCase):
    def setUp(self):
        self.probe = self.enterContext(
            patch("meetingbro.session.manager.memory_load_percent", return_value=50)
        )

    async def run_session(self, formal_device, preview_device):
        release = threading.Event()
        idle_preview = asyncio.Event()
        loop = asyncio.get_running_loop()
        overlap = []

        class Source:
            sample_rate = 16000

            async def stream(self):
                yield AudioChunk(samples=0.03 * np.sin(np.arange(16000, dtype=np.float32)),
                                 sample_rate=16000, start_time=0)
                while not (manager._state.fast_preview_skipped or overlap):
                    await asyncio.sleep(0.01)
                release.set()
                await idle_preview.wait()

        def formal(*args, **kwargs):
            release.wait(timeout=3)
            return [ASRSegment(start_time=0, end_time=0.5, text="Agenda.",
                               language="en", confidence=0.98)]

        def preview(*args, **kwargs):
            if not release.is_set():
                overlap.append(True)
            else:
                loop.call_soon_threadsafe(idle_preview.set)
            return []

        asr = Mock()
        asr.transcribe.side_effect = formal
        dedicated = Mock()
        dedicated.transcribe.side_effect = preview
        notes = Mock(uses_offline_notes=True)
        notes.summarize.return_value = "Agenda"
        notes.finalize_meeting.return_value = {"final_summary": "Complete"}
        manager = SessionManager(SessionConfig(
            Source(), asr, notes, None, Mock(), audio_chunk_seconds=1,
            asr_accumulation_seconds=1, pre_vad_enabled=False,
            preview_asr=dedicated, preview_asr_backend_name="qwen3",
            formal_asr_device=formal_device, preview_asr_device=preview_device,
            fast_preview_interval_seconds=0.2,
        ))
        self.addCleanup(manager._shutdown_executors)
        self.promotion_ticks = []
        promote = manager._promote_time_stranded_previews

        async def record_promotion(**kwargs):
            self.promotion_ticks.append(self.probe.call_count)
            await promote(**kwargs)

        manager._promote_time_stranded_previews = record_promotion
        try:
            await asyncio.wait_for(manager._run(), timeout=5)
        finally:
            release.set()
        asr.transcribe.assert_called_once()
        self.assertEqual(asr.transcribe.call_args.kwargs["quality_preset"], "realtime")
        self.assertEqual([seg.text for seg in manager._state.segments], ["Agenda."])
        self.assertTrue(idle_preview.is_set())
        return len(overlap)

    async def test_cpu_preview_waits_for_cpu_formal(self):
        self.assertEqual(await self.run_session("cpu", "cpu"), 0)

    async def test_initial_shared_caption_is_display_only(self):
        for pause in (False, True):
            with self.subTest(pause=pause):
                await self.run_initial_preview(pause)

    async def run_initial_preview(self, pause):
        started = asyncio.Event()
        release = threading.Event()
        loop = asyncio.get_running_loop()
        samples = 0.03 * np.sin(np.arange(12000, dtype=np.float32))

        class Source:
            sample_rate = 16000

            async def stream(self):
                yield AudioChunk(np.zeros_like(samples), 16000, 0)
                for i in range(1, 4):
                    yield AudioChunk(samples, 16000, i * 0.75)
                await started.wait()
                if pause:
                    await manager.pause()
                    await manager.resume()
                release.set()
                while manager._state.fast_preview_inflight:
                    await asyncio.sleep(0.01)
                yield AudioChunk(samples, 16000, 3)
                await asyncio.sleep(0.25)  # another preview tick must not repeat the decode

        def transcribe(audio, *args, **kwargs):
            if len(audio) == 36000:
                loop.call_soon_threadsafe(started.set)
                release.wait(timeout=3)
                text = "Draft."
            else:
                text = "Formal."
            return [ASRSegment(start_time=0, end_time=2, text=text,
                               language="en", confidence=0.98)]

        asr = Mock()
        asr.transcribe.side_effect = transcribe
        notes = Mock(uses_offline_notes=True)
        notes.summarize.return_value = "Agenda"
        notes.finalize_meeting.return_value = {"final_summary": "Complete"}
        manager = SessionManager(SessionConfig(
            Source(), asr, notes, None, Mock(), audio_chunk_seconds=0.75,
            fast_preview_enabled=False, initial_preview_enabled=True,
            fast_preview_interval_seconds=0.2, preview_asr_backend_name="shared",
        ))
        self.addCleanup(manager._shutdown_executors)
        with patch("meetingbro.audio.vad.SileroSpeechDetector.detect",
                   side_effect=lambda audio, sr: [SpeechSpan(0, len(audio))] if audio.any() else []):
            try:
                await asyncio.wait_for(manager._run(), timeout=5)
            finally:
                release.set()
        self.assertEqual([len(c.args[0]) for c in asr.transcribe.call_args_list], [36000, 48000])
        self.assertEqual(manager._state.fast_preview_emitted, 0 if pause else 1)
        self.assertEqual([seg.text for seg in manager._state.segments], ["Formal."])
        previews = []
        while not manager._event_queue.empty():
            event = manager._event_queue.get_nowait()
            if event.type == "transcript_preview":
                seg = event.payload["segment"]
                previews.append(seg and (seg["text"], seg["start_time"]))
        if pause:
            self.assertNotIn(("Draft.", 0.75), previews)
        else:
            self.assertEqual(previews[:2], [("Draft.", 0.75), None])

    async def test_preview_waits_through_pressure_and_cooldown(self):
        # Mixed devices allow a preview on tick one unless pressure suppresses it.
        self.probe.side_effect = [95, 95, 80, 80, 80]
        self.assertEqual(await self.run_session("cuda", "cpu"), 0)
        self.assertEqual(self.probe.call_count, 5)
        self.assertEqual(self.promotion_ticks, [5])

    async def test_mixed_devices_still_preview_during_formal(self):
        for devices in [("cuda", "cpu"), ("cpu", "cuda")]:
            with self.subTest(devices=devices):
                self.assertGreater(await self.run_session(*devices), 0)
