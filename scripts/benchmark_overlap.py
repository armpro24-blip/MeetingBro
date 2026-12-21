"""Offline ES2002b comparison: Mix-Headset WAV, manual ZIP, local small dir.

Baseline and pre-emphasis use a 4 s pre-VAD cap; offline8 uses 8 s, no filter.

Rank 15 s windows by overlapping normalized tokens within each window (positive
cross-speaker intersection; assign by onset). Top four before/after 900 s through
2160 s, then two densest zero-overlap controls from each partition. Extra:
next four after 900 s, added after initial comparison. Break ties by token
count then later start.
"""
import argparse
import asyncio
from contextlib import closing
import json
from pathlib import Path
import sys
import tempfile
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import asr_metrics
import benchmark_hard_clips as hard
import score_ami

MODES = ("baseline", "pre_emphasis", "offline8")
SPLITS = {
    "heavy": (405, 420, 705, 645),
    "held": (2085, 1590, 1350, 1320),
    "control": (825, 780, 1440, 1035),
    "extra": (1275, 1335, 1410, 1245),
}


def pre_emphasis(samples):
    """Boost consonants relative to low frequencies, preserving clip RMS."""
    filtered = samples.copy()
    filtered[1:] -= 0.8 * samples[:-1]
    norm = np.linalg.norm(filtered)
    if norm:
        filtered *= np.linalg.norm(samples) / norm
    return filtered


def _decode(samples, adapter, mode):
    from benchmark_long_meeting import ba

    with tempfile.TemporaryDirectory() as tmp, closing(ba.Storage(Path(tmp) / "bench.db")) as db:
        cpu, wall = time.process_time(), time.monotonic()
        if mode == "pre_emphasis":
            samples = pre_emphasis(samples)
        session_mode = "offline8" if mode == "offline8" else "offline4"
        segments, stats = asyncio.run(hard._session(samples, adapter, None, session_mode, db))
        stats.update(cpu_s=time.process_time() - cpu, wall_s=time.monotonic() - wall)
    return asr_metrics._words(" ".join(s.text for s in segments)), stats


def main():
    """Print per-clip and pooled metrics without transcripts."""
    from benchmark_long_meeting import _warm_model, ba
    import soundfile as sf

    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("wav", "archive", "small"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    _, words = score_ami.timed_reference(args.archive, "ES2002b")
    adapter = _warm_model(args.small)
    size = hard.clips.SECONDS * ba.TARGET_SR
    for split, starts in SPLITS.items():
        rows = {mode: [] for mode in MODES}
        for i, start in enumerate(starts):
            samples, rate = sf.read(str(args.wav), start=start * ba.TARGET_SR,
                                    frames=size, dtype="float32")
            ref = [w for w in words if start <= w.start < start + hard.clips.SECONDS]
            if rate != ba.TARGET_SR or samples.shape != (size,) or not ref:
                raise ValueError(f"Expected annotated 16 kHz mono clip at {start}")
            for mode in (reversed(rows) if i % 2 else rows):
                hyp, stats = _decode(samples, adapter, mode)
                counts = score_ami.overlap_alignment(ref, hyp)
                rows[mode].append(dict(**counts, **stats))
                print(json.dumps(dict(split=split, start=start, mode=mode, **rows[mode][-1])),
                      flush=True)
        for mode, results in rows.items():
            print(json.dumps(dict(split=split, mode=mode, totals=hard.aggregate(results))), flush=True)


if __name__ == "__main__":
    main()
