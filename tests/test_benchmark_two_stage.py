import asyncio
from contextlib import closing
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import benchmark_two_stage as bench
from meetingbro.audio.vad import SpeechSpan
from meetingbro.asr.base import ASRSegment


class TwoStageTests(unittest.TestCase):
    def test_future_timestamp_invalidates_summary(self):
        events = [(4, 2), (6, 5)]
        self.assertEqual(bench._formal_lag(events)["formal_end_lag_s"]["p50"], 1.5)
        self.assertEqual(bench._formal_lag(events + [(7, 9)]),
                         dict(invalid_formal_lags=1, formal_end_lag_s=None))

    def test_alignment(self):
        score = bench._score
        self.assertEqual(score("abc", "ac"), dict(words=3, edits=1, deletions=1))
        self.assertEqual(score("ab", "ba"), dict(words=2, edits=2, deletions=0))
        self.assertEqual(score("a", "ab"), dict(words=1, edits=1, deletions=0))

    def _session(self, adapter, duration):
        with tempfile.TemporaryDirectory() as tmp, closing(bench.ba.Storage(Path(tmp) / "db")) as db:
            path = Path(tmp) / "synthetic.wav"
            sf.write(path, 0.1 * np.sin(np.arange(duration * 16000) * 0.1), 16000)
            with patch.object(bench.replay.SileroSpeechDetector, "detect",
                              lambda self, samples, rate: [SpeechSpan(0, len(samples))]):
                return asyncio.run(bench._run(bench.replay._PacedWav(path), adapter, db, "candidate"))

    def test_only_formal_words_scored(self):
        class ASR:
            def transcribe(self, samples, rate, **kwargs):
                duration = len(samples) / rate
                text = "formal sentence" if duration > 3 else "draft sentence"
                return [ASRSegment(0, duration, text, "en", 0.99)]

        hyp, stats = self._session(ASR(), 4)
        self.assertEqual(hyp, ["formal", "sentence"])
        self.assertGreater(stats["previews"], 0)
        self.assertLess(stats["first_preview_s"], stats["first_formal_s"])
        self.assertGreaterEqual(stats["first_formal_s"], 4)
        self.assertGreater(max(stats["formal_windows_s"]), max(stats["preview_windows_s"]))

    def test_missing_preview_is_not_a_latency_win(self):
        class Silent:
            def transcribe(self, *args, **kwargs):
                return []

        with self.assertRaisesRegex(RuntimeError, "Short preview not demonstrated"):
            self._session(Silent(), 2)


if __name__ == "__main__":
    unittest.main()
