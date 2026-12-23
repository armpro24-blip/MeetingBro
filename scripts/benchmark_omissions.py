"""Replay public ES2002b through Balanced, scoring persisted events against timed AMI words."""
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
import benchmark_long_meeting as bench
import score_ami
from asr_metrics import _words


async def replay(audio, adapter, db, paced, threshold, *, clock=time.monotonic, route=None, trace=None,
                 allowed_warnings=()):
    """Return saved tokens, event times, block arrivals and replay diagnostics."""
    ba = bench.ba
    rate = ba.TARGET_SR
    block = round(ba.PROFILE_CHUNK_SECONDS * rate)
    arrivals = []

    class Source(ba.AudioSource):
        sample_rate = rate
        peak = 0

        async def stream(self):
            self.start = clock()
            for i in range(0, len(audio), block):
                samples = audio[i:i+block]
                if paced:
                    await asyncio.sleep(max(0, self.start + (i + len(samples)) / rate - time.monotonic()))
                else:
                    while manager._state.audio_input_backlog_seconds > 0.001:
                        await asyncio.sleep(0.005)
                if route is not None:
                    samples = route(i)
                arrivals.append(time.monotonic() - self.start)
                yield bench.AudioChunk(samples.copy(), rate, i / rate)
                self.peak = max(self.peak, manager._state.audio_input_backlog_seconds)

    source = Source()
    cfg = ba._baseline_config(forced_language="en", initial_preview_enabled=True,
                              preview_asr_backend_name="shared", pre_vad_max_segment_seconds=8.0)
    cfg["pre_vad_threshold"] = threshold
    manager = ba.SessionManager(ba.SessionConfig(
        audio_source=source, audio_source_name="sample", asr=adapter, storage=db, **cfg))
    notices, events = Counter(), {}
    await manager.start()
    try:
        async for event in manager.events():
            if event.type == "transcript_segment":
                received = time.monotonic() - source.start
                events[event.payload["id"]] = (event.payload["text"], received)
                if trace is not None:
                    trace.append(dict(received=received, **{k: event.payload[k] for k in
                                      ("start_time", "end_time", "text", "confidence")}))
            if event.type == "error":
                notices[event.payload["code"]] += 1
        await manager._task
    finally:
        await manager.stop()
    state = manager._state
    dropped = manager._audio_drop_total + manager._queue_drop_count + state.audio_input_queue_drop_total
    if len(arrivals) * block < len(audio) or dropped or notices.keys() - set(allowed_warnings) - {
        "asr_safeguard", "audio_backlog", "audio_recovered", "audio_all_silent", "asr_repetition"
    }:
        raise RuntimeError(f"Incomplete replay: {len(arrivals)} blocks, {dropped} drops, {notices}")
    segments = sorted(db.list_segments(manager.meeting_id), key=lambda s: s.start_time)
    hyp, times = [], []
    for seg in segments:
        text, received = events[seg.id]
        if text != seg.text or seg.id.startswith("preview-"):
            raise RuntimeError("Unexpected persisted segment")
        tokens = _words(text)
        hyp.extend(tokens)
        times.extend([received] * len(tokens))
    return hyp, times, arrivals, dict(paced=paced, threshold=threshold, wall_s=time.monotonic() - source.start,
                                     first_formal_s=min(times, default=None), formal=len(segments),
                                     notices=notices, drops=dropped, peak_backlog_s=source.peak,
                                     previews=state.fast_preview_emitted)


def main():
    """Score one continuous replay, optionally paced at capture speed."""
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("wav", "archive", "small"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--paced", action="store_true")
    parser.add_argument("--threshold", type=float, choices=(0.30, 0.15), default=0.30)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--seconds", type=int)
    args = parser.parse_args()
    if args.start < 0 or (args.seconds is not None and args.seconds <= 0):
        parser.error("Expected nonnegative start and positive duration")
    import onnxruntime
    onnxruntime.disable_telemetry_events()
    audio, rate = sf.read(str(args.wav), start=16000 * args.start, dtype="float32",
                          frames=16000 * args.seconds if args.seconds else -1)
    if rate != 16000 or audio.ndim != 1 or not audio.size:
        parser.error("Expected mono 16 kHz WAV")
    words = [w for w in score_ami.timed_reference(args.archive, "ES2002b")[1]
             if args.start <= w.start < args.start + len(audio) / rate]
    ends = [w.end - args.start for w in words for _ in _words(w.text)]
    if not ends:
        parser.error("No ES2002b reference tokens in interval")
    adapter = bench._warm_model(args.small)
    with tempfile.TemporaryDirectory() as tmp, closing(bench.ba.Storage(Path(tmp)/"run.db")) as db:
        hyp, times, arrivals, stats = asyncio.run(replay(audio, adapter, db, args.paced, args.threshold))
    matches = {}
    counts = score_ami.overlap_alignment(words, hyp, matches=matches)
    delays = []
    for i, j in matches.items():
        end = ends[i]
        if 0 < end <= len(audio) / rate:
            origin = end if args.paced else arrivals[int(np.ceil(end / bench.ba.PROFILE_CHUNK_SECONDS)) - 1]
            if times[j] >= origin:
                delays.append(times[j] - origin)
    print(json.dumps(dict(**stats, **counts, wer=counts["edits"]/counts["words"],
                          matched=len(matches), timed=len(delays),
                          delay_origin="word_end" if args.paced else "block_delivery",
                          delay_p50_p95_s=np.percentile(delays, [50, 95]).tolist() if delays else None)))


if __name__ == "__main__":
    main()
