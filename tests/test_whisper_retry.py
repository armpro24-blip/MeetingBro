import asyncio
from types import SimpleNamespace
from unittest import IsolatedAsyncioTestCase
from unittest.mock import Mock

import numpy as np

from meetingbro.asr.faster_whisper_adapter import FasterWhisperAdapter
from meetingbro.session.manager import SessionConfig, SessionManager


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
