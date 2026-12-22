import asyncio
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from benchmark_paced_inputs import BLOCK, evaluate, mix
from score_ami import TimedWord


def test_mix_pairs_microphone_and_remote_blocks():
    mic = np.zeros(2 * BLOCK, dtype=np.float32)
    remote = mic.copy()
    mic[:BLOCK] = 0.1
    remote[BLOCK:] = 0.2
    mixed = asyncio.run(mix(mic, remote))
    np.testing.assert_allclose(mixed, (1.2 * mic + remote) / 2.2)


def test_leaked_word_does_not_replace_missing_source_word():
    words = [TimedWord(10, "mic", "yes", 11), TimedWord(10.5, "remote", "no", 12)]
    wrong = (["yes", "no"], [3, 3], [], {})
    counts, separate = evaluate(words, 10, {"mic": wrong, "remote": ([], [], [], {})})
    assert counts == dict(words=2, edits=2, deletions=1, insertions=1)
    assert separate == {(0, 0): 2}
    counts, mixed = evaluate(words, 10, {None: wrong})
    assert counts["edits"] == 0
    assert mixed == {(0, 0): 2, (1, 0): 1}
