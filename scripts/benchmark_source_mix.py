"""Short known-source ES2002b trials; no microphone isolation or speaker oracle."""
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
from asr_metrics import _words
from score_ami import timed_reference


# Single-speaker spans selected from annotations before recognition.
PAIRS = (((1202.22, 1208.40), (2044.51, 2048.44)),
         ((1194.54, 1197.61), (2162.55, 2165.87)))
RATE = 16000


def score(a, b, hypothesis):
    """Minimum edits over all order-preserving interleavings, then fewest deletions."""
    # Short clips only. Each prefix consumes a word from A or B, or inserts
    # a hypothesis word. The reference ordering is never used for decoding.
    cost = {(0, 0, 0): (0, 0)}
    for i in range(len(a) + 1):
        for j in range(len(b) + 1):
            for k in range(len(hypothesis) + 1):
                choices = []
                if k:
                    e, d = cost[i, j, k - 1]
                    choices.append((e + 1, d))
                for src, n, x, y in ((a, i, i - 1, j), (b, j, i, j - 1)):
                    if n:
                        e, d = cost[x, y, k]
                        choices.append((e + 1, d + 1))
                        if k:
                            e, d = cost[x, y, k - 1]
                            choices.append((e + (src[n - 1] != hypothesis[k - 1]), d))
                if choices:
                    cost[i, j, k] = min(choices)
    edits, deletions = cost[len(a), len(b), len(hypothesis)]
    return dict(words=len(a) + len(b), edits=edits, deletions=deletions,
                insertions=len(hypothesis) - len(a) - len(b) + deletions)


def tracks(a, b, offset):
    """Align the same two sources at a specified offset on equal-length timelines."""
    x = np.pad(a, (0, len(b)))
    y = np.pad(b, (offset, len(a) - offset))
    if np.max(np.abs(x + y)) > 1:
        raise ValueError("Mix clips")
    return x, y


def _read(wav, interval, words):
    import soundfile as sf
    start, end = interval
    ref = [w for w in words if w.start < end and w.end > start]
    if len({w.speaker for w in ref}) != 1 or any(w.start < start or w.end > end for w in ref):
        raise ValueError(f"Expected whole words from one speaker at {start}")
    size = round((end - start) * RATE)
    audio, rate = sf.read(str(wav), start=round(start * RATE), frames=size, dtype="float32")
    if rate != RATE or audio.shape != (size,) or not np.any(audio):
        raise ValueError("Expected 16 kHz mono ES2002b headset mix")
    audio *= 0.025 / np.sqrt(np.mean(audio * audio))
    return audio, ref[0].speaker, [t for w in ref for t in _words(w.text)]


def _decode(audio, model):
    from benchmark_long_meeting import ba
    from benchmark_omissions import replay
    with tempfile.TemporaryDirectory() as tmp, closing(ba.Storage(Path(tmp) / "run.db")) as db:
        cpu = time.process_time()
        hyp, _, _, stats = asyncio.run(replay(audio, model, db, False, 0.30))
        return hyp, time.process_time() - cpu, stats["wall_s"], stats["notices"]


def main():
    """Print scores and summed session costs; no transcript or audio output."""
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("wav", "archive", "small"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    import onnxruntime
    from benchmark_long_meeting import _warm_model
    onnxruntime.disable_telemetry_events()
    _, words = timed_reference(args.archive, "ES2002b")
    model = _warm_model(args.small)
    for pair, (left, right) in enumerate(PAIRS, 1):
        a, speaker_a, ref_a = _read(args.wav, left, words)
        b, speaker_b, ref_b = _read(args.wav, right, words)
        if speaker_a == speaker_b:
            raise ValueError("Expected different speakers")
        for offset in (0, len(a)):
            x, y = tracks(a, b, offset)
            for separate in ((False, True) if pair == 1 else (True, False)):
                runs = [_decode(s, model) for s in ((x, y) if separate else (x + y,))]
                if separate:
                    parts = [score(ref_a, [], runs[0][0]), score(ref_b, [], runs[1][0])]
                    counts = {key: sum(p[key] for p in parts) for key in parts[0]}
                elif offset:
                    counts = score(ref_a + ref_b, [], runs[0][0])
                else:
                    counts = score(ref_a, ref_b, runs[0][0])
                print(json.dumps(dict(pair=pair, overlap=not offset, separate=separate,
                                      **counts, cpu_s=sum(r[1] for r in runs),
                                      wall_s=sum(r[2] for r in runs),
                                      notices=[r[3] for r in runs])), flush=True)


if __name__ == "__main__":
    main()
