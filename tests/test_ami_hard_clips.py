import sys
import unittest
from unittest.mock import Mock
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import ami_hard_clips as clips
import benchmark_hard_clips as bench


class ClipTests(unittest.TestCase):
    def test_extra_is_frozen_and_disjoint(self):
        self.assertEqual(bench.SPLITS["extra"], (930, 1050, 1140, 1320, 1440, 1560, 1680, 1980))
        starts = sorted(s for split in bench.SPLITS.values() for s in split)
        self.assertTrue(all(b - a >= clips.SECONDS for a, b in zip(starts, starts[1:])))

    def test_raw_calls_only_selected_adapter_once_with_whole_input(self):
        samples = object()
        for mode in ("standalone", "raw-whisper"):
            with self.subTest(mode=mode):
                whisper, qwen = Mock(), Mock()
                selected, other = (qwen, whisper) if mode == "standalone" else (whisper, qwen)
                result = bench._raw(mode, samples, 16000, whisper, qwen)
                selected.transcribe.assert_called_once_with(samples, 16000, forced_language="en")
                self.assertIs(result, selected.transcribe.return_value)
                other.transcribe.assert_not_called()

    def test_onset_and_normalization(self):
        words = [(14.9, "before"), (15, "A!"), (15, "B"), (30, "next")]
        self.assertEqual(clips.window(words, 15), ["a", "b"])

    def test_only_dense_development_blocks_ranked(self):
        words = [(s, "a " * n) for s, n in [(0, 40), (15, 39), (30, 42), (900, 45)]]
        segments = [{"start_time": 30, "text": "a " * 21}]
        self.assertEqual(clips.hardest(words, segments),
                         [(0, 40, 40, 1.0), (30, 42, 21, 0.5)])
        self.assertLessEqual(max(bench.SPLITS["hard"]) + clips.SECONDS, 900)
        self.assertGreaterEqual(min(bench.SPLITS["held"]), 900)

    def test_micro_not_mean_wer(self):
        rows = [dict(words=2, edits=2, input_drops=1), dict(words=8, edits=0, input_drops=0)]
        self.assertEqual(bench.aggregate(rows), dict(words=10, edits=2, input_drops=1, wer=0.2))


if __name__ == "__main__":
    unittest.main()
