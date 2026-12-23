"""Compare secondary word alignment strategies during paced AMI replay."""
import argparse
import asyncio
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from copy import copy
from functools import lru_cache
import json
from pathlib import Path
import tempfile
from threading import Lock
import time

import numpy as np

from benchmark_paced_inputs import (
    BLOCK, CHUNK, SECONDS, _words, bench, evaluate, mix, read, replay, routes, score_ami,
)
from score_secondary import align, fuse_words, tokens, unambiguous_text


def native_adapter(adapter, decoded):
    """Request words on secondary formal windows only, including retries."""
    secondary = copy(adapter)

    def for_window():
        window = adapter.for_window()
        if window is adapter:
            raise RuntimeError("Expected an isolated CPU window")
        transcribe = window._model.transcribe

        def with_words(samples, **options):
            options["word_timestamps"] = True
            segments, info = transcribe(samples, **options)
            window.native = list(segments)
            return window.native, info

        window._model.transcribe = with_words
        formal = window.transcribe

        def capture(*args, **kwargs):
            segments = formal(*args, **kwargs)
            # Only the last decode survives timestamp recovery or a retry.
            window.results = [(seg, raw.words) for seg, raw in zip(
                segments, (s for s in window.native if s.text.strip()), strict=True)]
            return segments

        window.transcribe = capture
        decoded.append(window)
        return window

    secondary.for_window = for_window
    return secondary


def native_words(decoded, event):
    """Fail on ambiguous or transformed deliveries rather than guess word ownership."""
    (seg, words), = [(s, w) for window in decoded for s, w in getattr(window, "results", [])
                     if s.text == event["text"] and s.confidence == event["confidence"]]
    offset = event["start_time"] - seg.start_time
    result = [dict(text=w.word, probability=w.probability, start=offset + w.start,
                   end=offset + w.end) for w in words if _words(w.word)]
    if [t for w in result for t in _words(w["text"])] != _words(event["text"]):
        raise ValueError("Native alignment changed normalized text")
    return result


def instrument_encoders(decoder, aligner, mode):
    """Count secondary CPU calls below the retry cache on clip-local copies."""
    secondary = copy(decoder)
    secondary._model = copy(decoder._model)
    alignment = copy(aligner)
    counts = dict(decode_encodes=0, alignment_encodes=0, hits=0)
    latest = None
    lock = Lock()

    def key(features):
        return features.shape, features.dtype, features.tobytes()

    def decode(features):
        nonlocal latest
        output = decoder._model.encode(features)
        counts["decode_encodes"] += 1
        if mode == "reuse":
            with lock:
                latest = (key(features), output)
        return output

    def encode(features):
        if mode == "reuse":
            with lock:
                if latest is not None and latest[0] == key(features):
                    counts["hits"] += 1
                    return latest[1]
        counts["alignment_encodes"] += 1
        return aligner.encode(features)

    secondary._model.encode = decode
    alignment.encode = encode
    return secondary, alignment, counts


async def run(inputs, mixed, models, mode):
    """Time both sessions and a serial fusion worker through last delivery."""
    native = mode == "native"
    skipped = 0
    clock = lru_cache(maxsize=1)(time.monotonic)
    primary, pending, flags, decoded = [], [], [], []
    routing = routes(*inputs.values(), mixed, flags, "context")
    secondary = native_adapter(models[1], decoded) if native else models[1]
    alignment, calls = models[2]._model, {}
    if mode in ("lazy", "reuse"):
        secondary, alignment, calls = instrument_encoders(secondary, alignment, mode)
    remote = list(inputs.values())[1]

    def deliver(event, history, available, words):
        nonlocal skipped
        if mode in ("lazy", "reuse"):
            text = unambiguous_text(models[2]._model, history, event)
            if text is not None:
                skipped += 1
                return dict(event, text=text, received=time.monotonic() - clock())
        if words is None:
            n = min(len(available), int(event["received"] // CHUNK))
            audio = remote[:n*BLOCK].copy()
            audio.reshape(n, BLOCK)[np.logical_not(available[:n])] = 0
            words = align(alignment, audio, event)
        text = fuse_words(history, event, words)
        return dict(event, text=text, received=time.monotonic() - clock())

    class Sink:
        def append(self, event):
            words = native_words(decoded, event) if native else None
            pending.append(worker.submit(deliver, event, primary.copy(), flags.copy(), words))

    with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack, ThreadPoolExecutor(1) as worker:
        jobs = []
        for i, (audio, model, trace) in enumerate(zip(inputs.values(), [models[0], secondary],
                                                      [primary, Sink()], strict=True)):
            db = bench.ba.Storage(Path(tmp) / f"{i}.db")
            stack.callback(db.close)
            jobs.append(replay(audio, model, db, True, 0.30, clock=clock, route=routing[i],
                               trace=trace, allowed_warnings=("asr_busy",)))
        before = time.process_time()
        streams = await asyncio.gather(*jobs)
        fused = [job.result() for job in pending]
        cpu = time.process_time() - before
    return dict(zip(inputs, (tokens(primary), tokens(fused)))), flags, dict(
        **calls, cpu_s=cpu, skipped=skipped, events=len(fused), peak_s=max(s[3]["peak_backlog_s"] for s in streams),
        busy=sum(s[3]["notices"]["asr_busy"] for s in streams))


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("directory", "archive", "small"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--independent", action="store_true")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--reuse", action="store_true", help="Compare live lazy alignment with exact encoder reuse")
    modes.add_argument("--lazy", action="store_true", help="Compare PR62 with conditional alignment instead of native timing")
    args = parser.parse_args()
    import onnxruntime
    onnxruntime.disable_telemetry_events()
    models = [bench._warm_model(args.small) for _ in range(3)]
    meeting = "ES2002c" if args.independent else "ES2002b"
    clips = [(575.3, 3)] if args.independent else [
        (216, 2), (314, 2), (2155, 3), (926, 3), (547.6, 2), (2029.1, 3)]
    _, reference = score_ami.timed_reference(args.archive, meeting)
    candidate = "lazy" if args.lazy else "native"
    baseline = "pr62"
    if args.reuse:
        baseline, candidate = "lazy", "reuse"
    totals = {baseline: Counter(), candidate: Counter()}
    lag = {mode: [] for mode in totals}
    secondary_lag = {mode: [] for mode in totals}
    for index, (start, channel) in enumerate(clips):
        inputs = {f"words/{meeting}.{chr(65+c)}.words.xml": read(args.directory, c, start, meeting)
                  for c in (1, channel)}
        mixed = await mix(*inputs.values())
        delays = {}
        previous = None
        outputs = {}
        for mode in (reversed(totals) if index % 2 else totals):
            runs, flags, stats = await run(inputs, mixed, models, mode)
            outputs[mode] = [r[0] for r in runs.values()]
            if previous is not None and flags != previous:
                raise ValueError("Routing changed")
            previous = flags
            words = [w for w in reference if w.start < start + SECONDS and w.end > start]
            if any(w.speaker not in inputs or w.start < start or w.end > start + SECONDS for w in words):
                raise ValueError("Unexpected speaker or partial word")
            counts, delays[mode] = evaluate(words, start, runs, flags)
            totals[mode].update(counts)
            totals[mode]["cpu_s"] += stats["cpu_s"]
            print(json.dumps(dict(start=start, mode=mode, **counts, **stats)), flush=True)
        print(json.dumps(dict(start=start, identical=outputs[baseline] == outputs[candidate])), flush=True)
        for key in delays[baseline].keys() & delays[candidate].keys():
            word = words[key[0]]
            block = int(((word.start + word.end) / 2 - start) // CHUNK)
            for mode in totals:
                lag[mode].append(delays[mode][key])
                if word.speaker == list(inputs)[1] and flags[block]:
                    secondary_lag[mode].append(delays[mode][key])
    for mode, counts in totals.items():
        secondary = secondary_lag[mode]
        print(json.dumps(dict(mode=mode, **counts, wer=counts["edits"]/counts["words"],
                              substitutions=counts["edits"]-counts["deletions"]-counts["insertions"],
                              secondary=len(secondary), secondary_s=sorted(secondary),
                              matched=len(lag[mode]), p50_p95_s=np.percentile(lag[mode], [50, 95]).tolist())))


if __name__ == "__main__":
    asyncio.run(main())
