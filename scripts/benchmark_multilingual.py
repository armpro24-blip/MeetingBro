"""Paced balanced PR53 (shared initial preview): pass a local small model directory.

One JSON row per session. Formal lag uses reported segment ends, not annotated
speech ends. Held sessions concatenate the same clips in opposite orders.
"""
import argparse
import asyncio
from collections import Counter
from contextlib import closing
import json
from pathlib import Path
import sys
import tempfile
import time

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent))
import benchmark_two_stage as bench
from benchmark_long_meeting import ba, _PacedWav, _warm_model


def score(language: str, reference: str, hypothesis: str) -> dict:
    """Minimum edits, preferring fewer deletions on ties."""
    words = language in {"en", "de"}
    tokenize = ba.asr_metrics._words if words else ba.asr_metrics._chars
    ref, hyp = tokenize(reference), tokenize(hypothesis)
    if not ref:
        raise ValueError("Empty reference")
    result = bench._score(ref, hyp)
    deletions = result["deletions"]
    insertions = len(hyp) - len(ref) + deletions
    errors = result["edits"]
    return dict(metric="WER" if words else "CER", reference_units=len(ref),
                deletions=deletions, insertions=insertions, errors=errors,
                rate=errors / len(ref))


async def _run(path, adapter, db, language, threshold, *, arrivals=None, observer=None):
    class Source(_PacedWav):
        peak = 0.0

        async def stream(self):
            async for chunk in super().stream():
                yield chunk
                self.peak = max(self.peak, manager._state.audio_input_backlog_seconds)

    source = Source(path)
    cfg = ba._baseline_config(
        forced_language=None if language == "mixed" else language,
        initial_preview_enabled=True, preview_asr_backend_name="shared",
        pre_vad_max_segment_seconds=8.0, pre_vad_threshold=threshold,
    )
    manager = ba.SessionManager(ba.SessionConfig(
        audio_source=source, audio_source_name="sample", asr=adapter, storage=db, **cfg))
    formal, notices = [], Counter()
    by_id = {}
    await manager.start()
    try:
        async for event in manager.events():
            if event.type == "transcript_segment":
                elapsed = time.monotonic() - source.start
                formal.append((elapsed, event.payload["end_time"]))
                if arrivals is not None:
                    by_id[event.payload["id"]] = elapsed
                if observer is not None:
                    observer.formal(event.payload, source.start, elapsed)
            elif event.type == "error":
                code = event.payload["code"]
                if code not in {"asr_safeguard", "audio_all_silent", "audio_backlog", "audio_recovered"}:
                    raise RuntimeError(code)
                notices[code] += 1
        await manager._task
    finally:
        await manager.stop()
    wall = time.monotonic() - source.start
    cpu = time.process_time() - source.cpu_start
    segments = sorted(db.list_segments(manager.meeting_id), key=lambda s: s.start_time)
    if not source.complete or any(s.id.startswith("preview-") for s in segments):
        raise RuntimeError("Incomplete replay or persisted preview")
    if arrivals is not None:
        arrivals.extend((s.text, by_id[s.id]) for s in segments)
    if observer is not None:
        observer.order = [s.id for s in segments]
    state = manager._state
    corrections = state.formal_timestamp_corrections
    return " ".join(s.text for s in segments), dict(
        duration_s=source.duration, cpu_s=cpu, wall_s=wall, peak_backlog_s=source.peak,
        formal_events=len(formal), persisted=len(segments), corrections=corrections,
        first_formal_s=formal[0][0] if formal else None,
        **bench._formal_lag(formal, corrections),
        source_drops=manager._audio_drop_total, event_drops=manager._queue_drop_count,
        input_drops=state.audio_input_queue_drop_total, notices=dict(notices))


def _cases(tmp):
    fixtures = json.loads(ba.DEFAULT_MANIFEST.read_text(encoding="utf-8"))["fixtures"]
    by_id = {f["id"]: f for f in fixtures}
    for f in fixtures:
        yield f["id"], ba.ROOT / f["path"], f["language"], f["ground_truth"]
    pair = [by_id["en_f1_noise"], by_id["de_de"]]
    for order in (pair, pair[::-1]):
        audio = []
        for f in order:
            samples, rate = sf.read(str(ba.ROOT / f["path"]), dtype="float32")
            audio.append(bench.replay._resample_mono(samples, rate, ba.TARGET_SR))
        path = tmp / "held.wav"
        sf.write(str(path), np.concatenate(audio), ba.TARGET_SR, subtype="FLOAT")
        yield "held_" + "_".join(f["id"] for f in order), path, "mixed", " ".join(
            f["ground_truth"] for f in order)


def main():
    """Replay each fixture with a fresh database and a warmed model."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("small", type=Path)
    parser.add_argument("--threshold", type=float, choices=(0.30, 0.15), default=0.30)
    args = parser.parse_args()
    import onnxruntime
    onnxruntime.disable_telemetry_events()
    adapter = _warm_model(args.small)
    with tempfile.TemporaryDirectory() as tmp:
        for name, path, language, ref in _cases(Path(tmp)):
            with closing(ba.Storage(Path(tmp) / (name + ".db"))) as db:
                hyp, stats = asyncio.run(_run(path, adapter, db, language, args.threshold))
            print(json.dumps(dict(id=name, threshold=args.threshold,
                                  **score(language, ref, hyp), **stats)), flush=True)


if __name__ == "__main__":
    main()
