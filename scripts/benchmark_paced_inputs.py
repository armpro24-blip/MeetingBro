"""Compare synchronized AMI headset inputs with MeetingBro's microphone/loopback mix."""
import argparse
import asyncio
from collections import Counter
from contextlib import ExitStack
from functools import lru_cache
import json
from pathlib import Path
import sys
import tempfile
import time

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent))
from benchmark_omissions import bench, replay, score_ami, _words
from meetingbro.audio.mixed import MixedAudioSource

RATE = 16000
SECONDS = 12
CHUNK = bench.ba.PROFILE_CHUNK_SECONDS
BLOCK = round(CHUNK * RATE)


async def mix(mic, remote):
    """Run the actual mixer on paired blocks before timing transcription."""
    class Track(bench.ba.AudioSource):
        sample_rate = RATE

        def __init__(self, data):
            self.data = data

        async def stream(self):
            for i in range(0, len(self.data), BLOCK):
                yield bench.AudioChunk(self.data[i:i+BLOCK], RATE, i / RATE)

    mixer = MixedAudioSource(chunk_seconds=CHUNK)
    mixer._mic, mixer._loopback = Track(mic), Track(remote)
    return np.concatenate([chunk.samples async for chunk in mixer.stream()])


def read(directory, channel, start):
    path = directory / f"ES2002b.Headset-{channel}.wav"
    audio, rate = sf.read(str(path), start=start * RATE, frames=SECONDS * RATE, dtype="float32")
    if rate != RATE or audio.shape != (SECONDS * RATE,) or not np.any(audio):
        raise ValueError(f"Expected 16 kHz mono headset speech in {path}")
    return audio


def evaluate(words, start, runs):
    """Score each independent stream against its own words, retaining common token IDs."""
    counts = Counter()
    delays = {}
    for speaker, (hyp, times, _, _) in runs.items():
        ref = [(i, w) for i, w in enumerate(words) if speaker is None or w.speaker == speaker]
        tokens = [(i, j, w.end - start) for i, w in ref for j, _ in enumerate(_words(w.text))]
        matches = {}
        result = score_ami.overlap_alignment([w for _, w in ref], hyp, matches=matches)
        counts.update({k: result[k] for k in ("words", "edits", "deletions", "insertions")})
        for i, j in matches.items():
            word, token, end = tokens[i]
            if times[j] >= end:
                delays[word, token] = times[j] - end
    return counts, delays


async def trial(inputs, models, words, start):
    # Both sessions pace blocks against the instant the first source starts.
    clock = lru_cache(maxsize=1)(time.monotonic)
    with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
        jobs = []
        for i, audio in enumerate(inputs.values()):
            db = bench.ba.Storage(Path(tmp) / f"{i}.db")
            stack.callback(db.close)
            jobs.append(replay(audio, models[i], db, True, 0.30, clock=clock))
        cpu = time.process_time()
        results = await asyncio.gather(*jobs)
        cpu = time.process_time() - cpu
    counts, delays = evaluate(words, start, dict(zip(inputs, results)))
    skew = max((abs(a - b) for a, b in zip(results[0][2], results[-1][2], strict=True)))
    return dict(**counts, cpu_s=cpu, skew_s=skew, streams=[r[3] for r in results]), delays


async def main():
    """Print per-clip scores and paired formal word-end latency."""
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("directory", "archive", "small"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    import onnxruntime
    onnxruntime.disable_telemetry_events()
    _, reference = score_ami.timed_reference(args.archive, "ES2002b")
    models = [bench._warm_model(args.small) for _ in range(2)]
    paired = {"mixed": [], "separate": []}
    for start, channel in ((216, 2), (314, 2), (2155, 3)):
        words = [w for w in reference if w.start < start + SECONDS and w.end > start]
        speakers = sorted({w.speaker for w in words})
        if speakers != [f"words/ES2002b.{s}.words.xml" for s in ("B", "C" if channel == 2 else "D")] or any(
                w.start < start or w.end > start + SECONDS for w in words):
            raise ValueError("Unexpected speaker or partial word")
        mic, remote = (read(args.directory, c, start) for c in (1, channel))
        separate = dict(zip(speakers, (mic, remote)))
        mixed = {None: await mix(mic, remote)}
        modes = {"mixed": mixed, "separate": separate}
        delays = {}
        for mode in (reversed(modes) if start == 314 else modes):
            stats, delays[mode] = await trial(modes[mode], models, words, start)
            print(json.dumps(dict(start=start, mode=mode, **stats)), flush=True)
        for key in delays["mixed"].keys() & delays["separate"].keys():
            for mode in modes:
                paired[mode].append(delays[mode][key])
    for mode, samples in paired.items():
        print(json.dumps(dict(mode=mode, matched=len(samples),
                              p50_p95_s=np.percentile(samples, [50, 95]).tolist() if samples else None)))


if __name__ == "__main__":
    asyncio.run(main())
