from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import benchmark_overlap as bench


def test_only_long_context_changes_cap_and_only_filter_changes_audio(monkeypatch):
    ba = SimpleNamespace(Storage=Mock())
    monkeypatch.setitem(sys.modules, "benchmark_long_meeting", SimpleNamespace(ba=ba))
    session = AsyncMock(return_value=([], {}))
    monkeypatch.setattr(bench.hard, "_session", session)
    samples = np.array([1, 1, -1], dtype=np.float32)
    adapter = object()
    assert set(bench.MODES) == {"baseline", "pre_emphasis", "offline8"}
    assert set(bench.EXPERIMENTS) == {"offline6", "pre_emphasis8"}
    for mode in bench.MODES + bench.EXPERIMENTS:
        bench._decode(samples, adapter, mode)
        audio, model, preview, setting, _ = session.await_args.args
        assert model is adapter and preview is None
        assert setting == ("offline" + mode[-1] if mode[-1].isdigit() else "offline4")
        expected = bench.pre_emphasis(samples) if mode.startswith("pre_emphasis") else samples
        np.testing.assert_array_equal(audio, expected)


def test_disjoint_clips():
    fresh = [s for split in bench.VALIDATION.values() for s in split]
    starts = sorted(fresh + [s for split in bench.SPLITS.values() for s in split])
    assert all(abs(a - b) >= 15 for a in fresh for split in bench.hard.SPLITS.values() for b in split)
    assert all(b - a >= 15 for a, b in zip(starts, starts[1:]))
    assert max(bench.SPLITS["heavy"]) + 15 <= 900 <= min(bench.SPLITS["held"])


def test_pre_emphasis_preserves_baseline_and_energy():
    samples = np.array([1, 1, -1], dtype=np.float32)
    result = bench.pre_emphasis(samples)
    np.testing.assert_array_equal(samples, [1, 1, -1])
    np.testing.assert_allclose(result / result[0], [1, 0.2, -1.8], atol=1e-6)
    np.testing.assert_allclose(np.linalg.norm(result), np.linalg.norm(samples), rtol=1e-6)
    np.testing.assert_array_equal(bench.pre_emphasis(np.zeros(3)), np.zeros(3))


def test_density_beam_uses_current_audio_and_ignores_partial_frame():
    assert bench.density_beam(np.ones(15999)) == 1
    assert bench.density_beam(np.zeros(16000)) == 1
    for active, expected in ((39, 1), (40, 2)):
        audio = np.zeros(16001, dtype=np.float32)
        audio[:active * 320] = 0.02
        audio[-1] = 1
        assert bench.density_beam(audio) == expected
        assert bench.density_beam(audio * 0.1) == expected


def test_density_beam_counts_frames_within_twenty_decibels():
    audio = np.ones(16000)
    audio[:12000] = 0.09
    assert bench.density_beam(audio) == 1
    audio[:12000] = 0.11
    assert bench.density_beam(audio) == 2
