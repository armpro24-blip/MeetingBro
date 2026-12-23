import io
from pathlib import Path
import sys
import unittest

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from benchmark_public_meetings import _german, _mandarin


class PublicMeetingTests(unittest.TestCase):
    def test_tier_order_markers_and_cut(self):
        grid = '\n'.join(f'xmin = {a}\nxmax = {b}\ntext = "{label}"'
                         for a, b, label in [(3, 5, "B<sil>"), (1, 4, "<%>A"), (106, 107, "C")])
        self.assertEqual(_mandarin(grid), "AB")
        with self.assertRaisesRegex(ValueError, "Clipped"):
            _mandarin('xmin = 105\nxmax = 107\ntext = "C"')

    def test_gold_audio_and_text_stay_in_order(self):
        rows = []
        for n, word in enumerate(("eins", "zwei"), 1):
            audio = io.BytesIO()
            sf.write(audio, np.array([n / 4], dtype="float32"), 16000, format="WAV", subtype="FLOAT")
            rows.append(dict(audio={"bytes": audio.getvalue()}, normalized_text=word,
                             is_gold_transcript=True))
        samples, ref = _german(rows)
        self.assertEqual(samples.tolist(), [8192, 16384])
        self.assertEqual(ref, "eins zwei")
        rows[1]["is_gold_transcript"] = False
        with self.assertRaisesRegex(ValueError, "gold"):
            _german(rows)
