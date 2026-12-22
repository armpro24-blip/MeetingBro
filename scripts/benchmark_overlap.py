"""Offline ES2002b comparison: Mix-Headset WAV, manual ZIP, local small dir.

Baseline and pre_emphasis use a 4 s pre-VAD cap; offline8 uses 8 s, no filter.
Use --modes to try offline6 (6 s) or pre_emphasis8 (8 s with filtering).

Rank 15 s windows by overlapping normalized tokens within each window (positive
cross-speaker intersection; assign by onset). Top four before/after 900 s through
2160 s, then two densest zero-overlap controls from each partition. Extra:
next four after 900 s, added after initial comparison. Break ties by token
count then later start. Validation: next four overlap and two densest zero-overlap
clips across both partitions, excluding these and benchmark_hard_clips splits.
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
EXPERIMENTS = ("offline6", "pre_emphasis8")
SPLITS = {
    "heavy": (405, 420, 705, 645),
    "held": (2085, 1590, 1350, 1320),
    "control": (825, 780, 1440, 1035),
    "extra": (1275, 1335, 1410, 1245),
}
VALIDATION = {"fresh": (1125, 1170, 1290, 1620), "fresh_control": (915, 1470)}


def density_beam(samples):
    """Choose beam 2 for sustained energy in a 16 kHz formal window."""
    if len(samples) < 16000:
        return 1
    # Concurrent voices may fill the gaps between syllables. Compare 20 ms
    # frames with loud speech in this window, independent of recording gain.
    frames = samples[:len(samples) // 320 * 320].reshape(-1, 320)
    power = np.mean(frames * frames, axis=1)
    loud = np.percentile(power, 90)
    return 2 if loud > 0 and np.mean(power >= loud / 100) >= 0.8 else 1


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
        if mode in ("pre_emphasis", "pre_emphasis8"):
            samples = pre_emphasis(samples)
        session_mode = {"baseline": "offline4", "pre_emphasis": "offline4",
                        "pre_emphasis8": "offline8"}.get(mode, mode)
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
    parser.add_argument("--modes", nargs="+", choices=MODES + EXPERIMENTS, default=MODES)
    parser.add_argument("--validation", action="store_true", help="Run only disjoint validation clips")
    args = parser.parse_args()
    _, words = score_ami.timed_reference(args.archive, "ES2002b")
    adapter = _warm_model(args.small)
    size = hard.clips.SECONDS * ba.TARGET_SR
    splits = VALIDATION if args.validation else SPLITS
    for split, starts in splits.items():
        rows = {mode: [] for mode in args.modes}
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
