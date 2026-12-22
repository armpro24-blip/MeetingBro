import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from benchmark_pause import reference, score
from score_ami import TimedWord


def test_pause_follows_latest_speaker_end_and_requires_full_gap():
    words = [
        TimedWord(10, "A", "One-two", 12),
        TimedWord(11, "B", "three", 11.2),
        TimedWord(12.6, "B", "four", 13),
        TimedWord(13.59, "A", "five", 14),
    ]
    tokens, endings = reference(words, 10, 14.5)
    assert tokens == ["one", "two", "three", "four", "five"]
    assert endings == {1: 2}
    assert reference(words, 10, 14.6)[1] == {1: 2, 4: 4}
    with pytest.raises(ValueError, match="word end"):
        reference([TimedWord(10, "A", "one")], 10, 14)


def test_latency_uses_formal_receipt_and_keeps_missed_endings_in_error_counts():
    result = score("a b c d e f g h".split(), {1: 1, 3: 2, 5: 3, 7: 4},
                   [("A b c", 1.5), ("e x g h extra", 3.9)])
    assert result == dict(words=8, wer=3 / 8, deletions=1, insertions=1, substitutions=1,
                          endings=4, ending_deletions=1, ending_matches=2,
                          invalid_lags=1, lags={1: 0.5})
