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


def read(directory, channel, start, meeting="ES2002b"):
    path = directory / f"{meeting}.Headset-{channel}.wav"
    audio, rate = sf.read(str(path), start=round(start * RATE), frames=SECONDS * RATE, dtype="float32")
    if rate != RATE or audio.shape != (SECONDS * RATE,) or not np.any(audio):
        raise ValueError(f"Expected 16 kHz mono headset speech in {path}")
    return audio


def simultaneous(mic, remote, threshold=0.5):
    """Test only the latest block, even when Silero sees preceding context."""
    detector = bench.SileroSpeechDetector(threshold=threshold)
    left, right = (detector.detect(x, RATE) for x in (mic, remote))
    if detector._warned_fallback:
        raise RuntimeError("Gate requires Silero")
    for a in left:
        for b in right:
            lo = max(len(mic) - BLOCK, a.start_frame, b.start_frame)
            hi = min(a.end_frame, b.end_frame)
            if hi > lo:
                quiet, loud = sorted(np.linalg.norm(x[lo:hi]) for x in (mic, remote))
                if loud and quiet >= loud / 4:
                    return True
    return False


def routes(mic, remote, mixed, flags, gate="block"):
    """Share one decision per arrived pair, keeping inactive remote time silent."""
    def dual(i):
        k = i // BLOCK
        if k == len(flags):
            # Context uses the session speech threshold and one past pair.
            lo = max(0, i - BLOCK) if gate == "context" else i
            flags.append(simultaneous(mic[lo:i+BLOCK], remote[lo:i+BLOCK],
                                      0.30 if gate == "context" else 0.5))
        return flags[k]

    def primary(i):
        return (mic if dual(i) else mixed)[i:i+BLOCK]

    def secondary(i):
        return remote[i:i+BLOCK] if dual(i) else np.zeros(BLOCK, dtype=remote.dtype)

    return primary, secondary


def diagnostics(words, start, flags):
    """Score positive-duration word intersections and routing cuts after replay."""
    truth = []
    for i in range(len(flags)):
        lo = start + i * CHUNK
        truth.append(any(a.speaker != b.speaker and
                         max(lo, a.start, b.start) < min(lo + CHUNK, a.end, b.end)
                         for a in words for b in words))
    cuts = [start + i * CHUNK for i in range(1, len(flags)) if flags[i] != flags[i-1]]
    return dict(trigger=[i for i, on in enumerate(flags) if on],
                truth=[i for i, on in enumerate(truth) if on], switches=len(cuts),
                split=[i for i, w in enumerate(words) if any(w.start < t < w.end for t in cuts)])


def evaluate(words, start, runs, flags=None):
    """Score each independent stream against its own words, retaining common token IDs."""
    counts = Counter()
    delays = {}
    streams = list(runs)
    def owner(w):
        if flags is not None and w.speaker == streams[1]:
            block = int(((w.start + w.end) / 2 - start) // CHUNK)
            if not flags[block]:
                return streams[0]
        return w.speaker

    for speaker, (hyp, times, _, _) in runs.items():
        ref = [(i, w) for i, w in enumerate(words) if speaker is None or owner(w) == speaker]
        tokens = [(i, j, w.end - start) for i, w in ref for j, _ in enumerate(_words(w.text))]
        matches = {}
        result = score_ami.overlap_alignment([w for _, w in ref], hyp, matches=matches)
        counts.update({k: result[k] for k in ("words", "edits", "deletions", "insertions")})
        for i, j in matches.items():
            word, token, end = tokens[i]
            if times[j] >= end:
                delays[word, token] = times[j] - end
    return counts, delays


async def trial(inputs, models, words, start, gated_mix=None, gate="block", traces=None):
    # Both sessions pace blocks against the instant the first source starts.
    clock = lru_cache(maxsize=1)(time.monotonic)
    flags = [] if gated_mix is not None else None
    routing = routes(*inputs.values(), gated_mix, flags, gate) if flags is not None else [None] * len(inputs)
    with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
        jobs = []
        for i, audio in enumerate(inputs.values()):
            db = bench.ba.Storage(Path(tmp) / f"{i}.db")
            stack.callback(db.close)
            jobs.append(replay(audio, models[i], db, True, 0.30, clock=clock, route=routing[i],
                               trace=traces[i] if traces is not None else None))
        cpu = time.process_time()
        results = await asyncio.gather(*jobs)
        cpu = time.process_time() - cpu
    counts, delays = evaluate(words, start, dict(zip(inputs, results)), flags)
    details = diagnostics(words, start, flags) if flags is not None else {}
    if flags is not None:
        details["split_timed_matches"] = sum(i in details["split"] for i, _ in delays)
    skew = max((abs(a - b) for a, b in zip(results[0][2], results[-1][2], strict=True)))
    return dict(**counts, **details, cpu_s=cpu, skew_s=skew, streams=[r[3] for r in results]), delays


async def main():
    """Print per-clip scores and paired formal word-end latency."""
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("directory", "archive", "small"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--gate", action="store_true", help="Include gated trials and solo control")
    parser.add_argument("--context", action="store_true", help="Compare both gates alone")
    parser.add_argument("--reserved", action="store_true", help="Use only the extra 658 s clip")
    parser.add_argument("--held-out", action="store_true", help="Compare gates on ES2002c")
    parser.add_argument("--fresh", type=float, choices=(897.1, 1657.1),
                        help="Use a disjoint ES2002c overlap clip")
    parser.add_argument("--cache", type=Path, help="New local JSONL file for paired gate rescoring")
    args = parser.parse_args()
    if args.fresh:
        if args.held_out:
            parser.error("Choose either --fresh or --held-out")
        args.held_out = True
    if args.held_out and (args.reserved or args.gate):
        parser.error("--held-out selects its own gate comparison and clip")
    if args.held_out:
        args.context = True
    if args.cache and not args.context:
        parser.error("--cache requires --context or --held-out")
    meeting = "ES2002c" if args.held_out else "ES2002b"
    import onnxruntime
    onnxruntime.disable_telemetry_events()
    _, reference = score_ami.timed_reference(args.archive, meeting)
    if args.cache:
        args.cache.touch(exist_ok=False)
    models = [bench._warm_model(args.small) for _ in range(2)]
    paired = {"mixed": [], "separate": []}
    clips = [(216, 2), (314, 2), (2155, 3)]
    if args.gate or args.context:
        paired["gated"] = []
        clips.extend([(926, 3), (547.6, 2), (2029.1, 3)])
    if args.context:
        paired = {"gated": [], "context": []}
    if args.reserved:
        clips = [(658, 3)]
    if args.held_out:
        clips = [(args.fresh, 3)] if args.fresh else [(121.2, 3), (1623.4, 3)]
    totals = {mode: Counter() for mode in paired}
    for start, channel in clips:
        words = [w for w in reference if w.start < start + SECONDS and w.end > start]
        speakers = [f"words/{meeting}.{s}.words.xml" for s in ("B", "C" if channel == 2 else "D")]
        expected = speakers[1:] if start == 926 else speakers
        if sorted({w.speaker for w in words}) != expected or any(
                w.start < start or w.end > start + SECONDS for w in words):
            raise ValueError("Unexpected speaker or partial word")
        mic, remote = (read(args.directory, c, start, meeting) for c in (1, channel))
        separate = dict(zip(speakers, (mic, remote)))
        mixed = {None: await mix(mic, remote)}
        modes = {mode: mixed if mode == "mixed" else separate for mode in paired}
        delays = {}
        for mode in (reversed(modes) if start in (314, 926, 2029.1) else modes):
            gate = "context" if mode == "context" else "block"
            traces = [[], []] if args.cache else None
            stats, delays[mode] = await trial(modes[mode], models, words, start,
                                             mixed[None] if mode in ("gated", "context") else None,
                                             gate, traces)
            if args.cache:
                with args.cache.open("a", encoding="utf-8") as cache:
                    print(json.dumps(dict(start=start, gate=gate, speakers=speakers,
                                          stats=stats, traces=traces)), file=cache)
            totals[mode].update({k: stats[k] for k in ("words", "edits", "deletions", "insertions", "cpu_s")})
            print(json.dumps(dict(start=start, mode=mode, **stats)), flush=True)
        for key in set.intersection(*(set(d) for d in delays.values())):
            for mode in modes:
                paired[mode].append(delays[mode][key])
    for mode, samples in paired.items():
        total = totals[mode]
        print(json.dumps(dict(mode=mode, **total, wer=total["edits"]/total["words"], matched=len(samples),
                              p50_p95_s=np.percentile(samples, [50, 95]).tolist() if samples else None)))


if __name__ == "__main__":
    asyncio.run(main())
