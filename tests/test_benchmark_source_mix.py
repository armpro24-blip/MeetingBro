import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from benchmark_source_mix import score, tracks


def test_interleaving_keeps_order_within_each_voice():
    assert score("ab", "cd", "cadb")["edits"] == 0
    assert score("ab", "cd", "bacd")["edits"] > 0
    assert score("ab", "cd", "ab") == dict(words=4, edits=2, deletions=2, insertions=0)
    assert score("ab", "cd", "acxdb") == dict(words=4, edits=1, deletions=0, insertions=1)
    assert score("ab", "", "ba") == dict(words=2, edits=2, deletions=0, insertions=0)


def test_matched_sources_and_clipping():
    a, b = np.array([0.25, 0.5]), np.array([-0.5])
    x, y = tracks(a, b, 0)
    u, v = tracks(a, b, len(a))
    np.testing.assert_array_equal(x, u)
    np.testing.assert_array_equal(x + y, [-0.25, 0.5, 0])
    np.testing.assert_array_equal(u + v, [0.25, 0.5, -0.5])
    with pytest.raises(ValueError, match="clips"):
        tracks(a, np.ones(2), 0)
