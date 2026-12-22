import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from benchmark_multilingual import score


class ScoreTests(unittest.TestCase):
    def test_word_errors(self):
        for language in ("en", "de"):
            with self.subTest(language=language):
                self.assertEqual(score(language, "Alpha, beta!", "ALPHA gamma extra"),
                                 dict(metric="WER", reference_units=2, errors=2,
                                      deletions=0, insertions=1, rate=1.0))

    def test_character_errors(self):
        for language, ref, hyp in (("zh", "\u4e2d\u6587", "\u4e2d"),
                                   ("mixed", "Ich, go.", "IC GO")):
            with self.subTest(language=language):
                n = 2 if language == "zh" else 5
                self.assertEqual(score(language, ref, hyp),
                                 dict(metric="CER", reference_units=n, errors=1,
                                      deletions=1, insertions=0, rate=1 / n))

    def test_empty_output_is_all_deletions(self):
        self.assertEqual(score("en", "one two", "")["deletions"], 2)

    def test_tied_alignment_prefers_substitutions(self):
        self.assertEqual(score("mixed", "AB", "BA")["deletions"], 0)

    def test_empty_reference_rejected(self):
        with self.assertRaisesRegex(ValueError, "Empty reference"):
            score("zh", "...", "abc")


if __name__ == "__main__":
    unittest.main()
