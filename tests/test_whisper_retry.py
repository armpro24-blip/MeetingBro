import asyncio
from collections import deque
from types import SimpleNamespace
from unittest import IsolatedAsyncioTestCase, TestCase
from unittest.mock import Mock

import numpy as np

from meetingbro.asr.faster_whisper_adapter import FasterWhisperAdapter
from meetingbro.audio.capture import AudioChunk
from meetingbro.session.manager import SessionConfig, SessionManager, snapshot_audio_span


class FragmentTests(TestCase):
    def test_padding_runaway_redecodes_whole_fragment_once(self):
        adapter = FasterWhisperAdapter()
        adapter._model = Mock()
        info = SimpleNamespace(language="en")
        real = SimpleNamespace(start=0, end=.75, text="for us")
        runaway = [SimpleNamespace(start=i, end=i+1, text="invented") for i in range(3)]
        adapter._model.transcribe.side_effect = [(iter(runaway), info), ([real], info)]
        result = adapter.transcribe(np.ones(12000, np.float32), 16000, offset_seconds=10)
        self.assertEqual([(s.text, s.start_time, s.end_time) for s in result],
                         [("for us", 10, 10.75)])
        self.assertTrue(adapter._model.transcribe.call_args.kwargs["without_timestamps"])

    def test_short_word_with_rounded_end_needs_no_retry(self):
        adapter = FasterWhisperAdapter()
        adapter._model = Mock()
        word = SimpleNamespace(start=0, end=1, text="Yes")
        adapter._model.transcribe.return_value = ([word], SimpleNamespace(language="en"))
        result = adapter.transcribe(np.ones(12000, np.float32), 16000)
        self.assertEqual(result[0].text, "Yes")
        adapter._model.transcribe.assert_called_once()


class RetryAudioTests(TestCase):
    def snapshot(self, *spans):
        chunks = deque(
            AudioChunk(samples=np.arange(start, end, dtype=np.float32),
                       sample_rate=100, start_time=start / 100)
            for start, end in spans
        )
        return snapshot_audio_span(chunks, 4, 7, margin_seconds=0.35)

    def test_incomplete_or_discontinuous_core_is_not_retry_audio(self):
        for spans in (
            [(700, 800)], [(401, 735)], [(365, 699)],
            [(365, 500), (501, 735)], [(365, 501), (500, 735)],
        ):
            with self.subTest(spans=spans):
                self.assertIsNone(self.snapshot(*spans))

    def test_contiguous_core_allows_clipped_margins(self):
        for spans, start, end in (
            ([(300, 500), (500, 800)], 365, 735),
            ([(400, 700)], 400, 700),
            ([(365, 370), (390, 710), (720, 735)], 390, 710),
        ):
            with self.subTest(spans=spans):
                samples, rate, actual_start = self.snapshot(*spans)
                self.assertEqual(rate, 100)
                self.assertAlmostEqual(actual_start, start / rate)
                np.testing.assert_array_equal(samples, np.arange(start, end))


class RetryTests(IsolatedAsyncioTestCase):
    def test_preview_does_not_condition_formal_transcription(self):
        config = SessionConfig(
            None, Mock(), None, None, Mock(),
            preview_asr=Mock(), fast_preview_enabled=True, preview_asr_backend_name="qwen3",
        )
        manager = SessionManager(config)
        self.addCleanup(manager._shutdown_executors)
        self.assertTrue(manager._has_dedicated_preview_asr())
        manager._state.fast_preview_segment = SimpleNamespace(text="Unconfirmed caption")
        self.assertIsNone(manager._build_whisper_prompt())
        config.vocabulary_hint = "Acme, Berlin"
        self.assertEqual(manager._build_whisper_prompt(), "Glossary: Acme, Berlin.")

    async def test_only_matching_encodings_are_reused_within_one_window(self):
        encoded = []
        beams = []

        class Model:
            def encode(self, features):
                encoded.append(features.item())
                return features.item()

            def transcribe(self, samples, beam_size, **kwargs):
                beams.append(beam_size)
                detected = self.encode(np.array([1]))
                decoded = self.encode(np.array([2]))
                segment = SimpleNamespace(
                    text=f"{detected}:{decoded}:{beam_size}", start=0, end=1,
                    avg_logprob=-0.95, no_speech_prob=0.7,
                )
                return [segment], SimpleNamespace(language="en")

        asr = FasterWhisperAdapter()
        asr._model = Model()
        manager = SessionManager(SessionConfig(None, asr, None, None, Mock()))
        self.addCleanup(manager._shutdown_executors)
        for _ in range(2):
            segments = await manager._transcribe_window(
                asyncio.get_running_loop(), np.zeros(16000, dtype=np.float32), 16000,
                prompt=None, forced_language=None,
            )
            self.assertEqual(segments[0].text, "1:2:5")
        self.assertEqual(beams, [1, 5, 1, 5])
        self.assertEqual(encoded, [1, 2, 1, 2])
