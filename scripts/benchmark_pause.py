"""Measure formal caption latency after natural pauses in AMI ES2002b.

Run with ES2002b.Mix-Headset.wav, ami_public_manual_1.6.2.zip and a local
Whisper small directory. Use --schedule with this script on PR #52 and the
new backend for 735-814 s. Add --held for 145-226 s. Compare the same ending
indices in both lag maps and check input and saved transcript digests.
Measure formal event receipt minus the annotated speech end before a gap of
at least 600 ms across speakers. Pair exact final-token matches in both runs.

Scheduling vs PR #52, warmed CPU int8, four threads, one paced pair per split:
median/p95 fell from 10.51/12.33 s to 2.19/5.73 s on seven matched endings.
On the held excerpt one of four matched endings improved by 8.30 s. The
others changed by at most 16 ms. Formal inputs and saved text and times
matched in both pairs.

Without --schedule, reproduce the earlier confidence experiment on PR #52
(648-669 s, or 735-814 s with --held). With the same Balanced settings,
lowering confidence from 0.75 to 0.60 gave no clear gain. Discovery had one
paired ending out of four. On seven paired held-out endings out of 13, median
lag was 10.507 vs 10.506 s and p95 was 12.352 vs 12.378 s. Both runs deleted
four endings. Both had 95 errors in 207 words (52 deletions, 18 insertions,
25 substitutions), 1.5 s peak queued audio and zero drops.
"""
import argparse
import asyncio
from collections import Counter
from contextlib import closing
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import asr_metrics
import score_ami


def reference(words, start, stop):
    """Use onset order for WER, latest active word end for each pause."""
    tokens, endings = [], {}
    end = last = None
    for word in words:
        if not start <= word.start < stop:
            continue
        if word.end is None:
            raise ValueError("Missing annotated word end")
        if end is not None and word.start - end >= 0.6 - 1e-8:
            endings[last] = end - start
        parts = asr_metrics._words(word.text)
        tokens.extend(parts)
        if parts and (end is None or word.end >= end):
            end, last = word.end, len(tokens) - 1
    # Require the full pause inside the clip, never infer it from EOF.
    if end is not None and stop - end >= 0.6 - 1e-8:
        endings[last] = end - start
    if not tokens or not endings:
        raise ValueError("Missing reference words or pauses")
    return tokens, endings


def score(ref, endings, events):
    """Minimum edit alignment, breaking ties diagonal, deletion, insertion as in score_ami."""
    hyp = [(token, t) for text, t in events for token in asr_metrics._words(text)]
    costs = [list(range(len(hyp) + 1))]
    for i, word in enumerate(ref, 1):
        prev, row = costs[-1], [i]
        for j, (guess, _) in enumerate(hyp, 1):
            row.append(min(prev[j - 1] + (word != guess), prev[j] + 1, row[-1] + 1))
        costs.append(row)

    i, j = len(ref), len(hyp)
    deleted = inserted = end_deleted = invalid = 0
    lags = {}
    while i or j:
        if i and j and costs[i][j] == costs[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1][0]):
            i, j = i - 1, j - 1
            if i in endings and ref[i] == hyp[j][0]:
                lag = hyp[j][1] - endings[i]
                if lag < 0:
                    invalid += 1
                else:
                    lags[i] = lag
        elif i and costs[i][j] == costs[i - 1][j] + 1:
            i -= 1
            deleted += 1
            end_deleted += i in endings
        else:
            j -= 1
            inserted += 1
    edits = costs[-1][-1]
    return dict(words=len(ref), wer=edits / len(ref), deletions=deleted, insertions=inserted,
                substitutions=edits - deleted - inserted, endings=len(endings),
                ending_deletions=end_deleted, ending_matches=len(lags) + invalid,
                invalid_lags=invalid, lags=lags)


async def replay(path, adapter, db, confidence):
    import benchmark_long_meeting as bench

    class Source(bench._PacedWav):
        peak = 0.0

        async def stream(self):
            async for chunk in super().stream():
                yield chunk
                # Reader resumes after enqueue, before the next capture deadline.
                self.peak = max(self.peak, manager._state.audio_input_backlog_seconds)

    source = Source(path)
    ba = bench.ba
    cfg = ba._baseline_config(
        forced_language="en", initial_preview_enabled=True, preview_asr_backend_name="shared",
        pre_vad_max_segment_seconds=8.0, silence_commit_min_confidence=confidence,
    )
    inputs = hashlib.sha256()

    class Manager(ba.SessionManager):
        async def _transcribe_window(self, loop, samples, sample_rate, **kwargs):
            inputs.update(repr((len(samples), sample_rate, kwargs)).encode())
            inputs.update(samples)
            return await super()._transcribe_window(loop, samples, sample_rate, **kwargs)

    manager = Manager(ba.SessionConfig(
        audio_source=source, audio_source_name="sample", asr=adapter, storage=db, **cfg))
    formal, notices = {}, Counter()
    await manager.start()
    try:
        async for event in manager.events():
            if event.type == "transcript_segment":
                formal[event.payload["id"]] = (event.payload["text"], time.monotonic() - source.start)
            elif event.type == "error":
                code = event.payload["code"]
                if code not in {"asr_safeguard", "audio_backlog", "audio_recovered"}:
                    raise RuntimeError(code)
                notices[code] += 1
        await manager._task
    finally:
        await manager.stop()
    state = manager._state
    drops = manager._audio_drop_total + manager._queue_drop_count + state.audio_input_queue_drop_total
    if not source.complete or drops:
        raise RuntimeError(f"Incomplete replay or drops: {drops}")
    segments = sorted(db.list_segments(manager.meeting_id), key=lambda s: s.start_time)
    if any(s.id.startswith("preview-") or formal[s.id][0] != s.text for s in segments):
        raise RuntimeError("Persisted segment differs from formal event")
    saved = [(s.start_time, s.end_time, s.text) for s in segments]
    return [formal[s.id] for s in segments], dict(
        input_sha256=inputs.hexdigest(), saved_sha256=hashlib.sha256(repr(saved).encode()).hexdigest(),
        peak_backlog_s=source.peak, drops=drops, notices=dict(notices),
        previews=state.fast_preview_emitted, formal=len(segments))


def main():
    """Print aggregate errors and endpoint lags for the selected experiment."""
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("wav", "archive", "small"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--held", action="store_true")
    parser.add_argument("--schedule", action="store_true", help="Measure the current backend at PR #52 confidence")
    args = parser.parse_args()
    import soundfile as sf
    import benchmark_long_meeting as bench
    import onnxruntime
    onnxruntime.disable_telemetry_events()

    if args.schedule:
        start, stop = (145, 226) if args.held else (735, 814)
        thresholds = [0.75]
    else:
        start, stop = (735, 814) if args.held else (648, 669)
        thresholds = [0.60, 0.75] if args.held else [0.75, 0.60]
    ref, endings = reference(score_ami.timed_reference(args.archive, "ES2002b")[1], start, stop)
    audio, rate = sf.read(str(args.wav), start=start * 16000, frames=(stop - start) * 16000, dtype="float32")
    if rate != 16000 or audio.shape != ((stop - start) * rate,):
        parser.error("Expected complete mono 16 kHz ES2002b")
    adapter = bench._warm_model(args.small)
    results = {}
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "clip.wav"
        sf.write(str(path), audio, rate, subtype="FLOAT")
        for confidence in thresholds:
            with closing(bench.ba.Storage(Path(tmp) / f"{confidence}.db")) as db:
                events, stats = asyncio.run(replay(path, adapter, db, confidence))
            result = score(ref, endings, events)
            results[confidence] = result["lags"]
            print(json.dumps(dict(start=start, confidence=confidence, **result, **stats)), flush=True)
    common = set.intersection(*(set(lags) for lags in results.values()))
    for confidence, lags in results.items():
        values = [lags[i] for i in common]
        print(json.dumps(dict(confidence=confidence, measured=len(values),
                              p50_p95_s=np.percentile(values, [50, 95]).tolist() if values else None)))


if __name__ == "__main__":
    main()
