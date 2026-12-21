"""Paced ES2002b: desktop balanced without Qwen vs shared short previews + longer formal VAD.

Pass WAV manual.zip local-small; --full replaces the four fixed clips with one
continuous session per mode. Metrics only; all times relative to capture start.
"""
import argparse
import asyncio
from contextlib import closing
from collections import Counter
import json
from pathlib import Path
import sys
import tempfile
import time

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent))
import benchmark_hard_clips as hard
import benchmark_long_meeting as replay
from benchmark_long_meeting import ba


class _Probe(ba.SessionManager):
    """Observe actual ASR inputs, not VAD caps or returned timestamp estimates."""

    def __init__(self, config):
        super().__init__(config)
        self.formal_windows = []
        self.preview_windows = []
        self.preview_failed = False

    async def _transcribe_window(self, loop, samples, sample_rate, **kwargs):
        self.formal_windows.append(len(samples) / sample_rate)
        return await super()._transcribe_window(loop, samples, sample_rate, **kwargs)

    async def _transcribe_fast_preview_window(self, loop, samples, sample_rate, **kwargs):
        self.preview_windows.append(len(samples) / sample_rate)
        try:
            return await super()._transcribe_fast_preview_window(loop, samples, sample_rate, **kwargs)
        except Exception:
            self.preview_failed = True
            raise


def _score(ref, hyp):
    # Lexicographic cost: fewest deletions among minimum-edit alignments.
    row = [(j, 0) for j in range(len(hyp) + 1)]
    for i, word in enumerate(ref, 1):
        prev, row = row, [(i, i)]
        for j, guess in enumerate(hyp, 1):
            sub, d = prev[j - 1]
            delete, dd = prev[j]
            insert, di = row[-1]
            row.append(min((sub + (word != guess), d), (delete + 1, dd + 1), (insert + 1, di)))
    edits, deletions = row[-1]
    return dict(words=len(ref), edits=edits, deletions=deletions)


def _formal_lag(formal, corrections=0):
    # Future ASR timestamps (observed on ES2002b) are not low latency.
    values = [t - end for t, end in formal]
    invalid = sum(not np.isfinite(v) or v < 0 for v in values)
    stats = None
    # A corrected window boundary is not a measured speech end.
    if values and not invalid and not corrections:
        stats = {f"p{p}": float(np.percentile(values, p)) for p in (50, 95)}
    return dict(invalid_formal_lags=invalid, formal_end_lag_s=stats)


async def _run(source, adapter, db, mode):
    candidate = mode == "candidate"
    # Deliberately share one Whisper executor. Dedicated previews can be promoted
    # to formal drafts by SessionManager, which would contaminate this comparison.
    cfg = ba._baseline_config(forced_language="en", fast_preview_enabled=candidate,
                              preview_asr_backend_name="shared", preview_asr_fallback_on_error=False)
    if candidate:
        cfg.update(pre_vad_max_segment_seconds=8.0, fast_preview_window_seconds=3.0)
    manager = _Probe(ba.SessionConfig(audio_source=source, audio_source_name="sample",
                                      asr=adapter, storage=db, **cfg))
    previews = {}
    formal = []
    notices = Counter()
    await manager.start()
    try:
        async for event in manager.events():
            if event.type == "error":
                code = event.payload["code"]
                if code not in {"asr_safeguard", "audio_all_silent", "audio_backlog", "audio_recovered"}:
                    raise RuntimeError(code)
                notices[code] += 1
            elif event.type == "transcript_segment":
                formal.append((time.monotonic() - source.start, event.payload["end_time"]))
            elif event.type == "transcript_preview":
                seg = event.payload["segment"]
                # Exclude null clears, pending formal hypotheses and repeated IDs.
                if seg and seg["id"].startswith("preview-") and seg["text"].strip():
                    previews.setdefault(seg["id"], time.monotonic() - source.start)
        await manager._task
    finally:
        await manager.stop()
    wall = time.monotonic() - source.start
    cpu = time.process_time() - source.cpu_start
    state = manager._state
    segments = sorted(db.list_segments(manager.meeting_id), key=lambda s: s.start_time)
    if not source.complete or manager.preview_failed or manager._preview_asr_disabled:
        raise RuntimeError("Incomplete replay or preview failure")
    if any(s.id.startswith("preview-") for s in segments):
        raise RuntimeError("Preview persisted")
    if candidate and (not manager.preview_windows or not previews or max(manager.preview_windows) > 3):
        raise RuntimeError("Short preview not demonstrated")
    if not segments:
        raise RuntimeError("No formal segments to score")
    stats = dict(wall_s=wall, cpu_s=cpu, formal_events=len(formal),
                 first_formal_s=formal[0][0] if formal else None,
                 formal_timestamp_corrections=state.formal_timestamp_corrections,
                 **_formal_lag(formal, state.formal_timestamp_corrections),
                 formal_windows_s=manager.formal_windows, preview_windows_s=manager.preview_windows,
                 first_preview_s=next(iter(previews.values()), None), previews=len(previews),
                 preview_attempts=state.fast_preview_attempts, preview_skips=state.fast_preview_skipped,
                 source_drops=manager._audio_drop_total, input_drops=state.audio_input_queue_drop_total,
                 event_drops=manager._queue_drop_count, safeguards=notices["asr_safeguard"],
                 notices=dict(notices), peak_rss_bytes=replay._peak_rss_bytes())
    return hard.asr_metrics._words(" ".join(s.text for s in segments)), stats


def main():
    """Print per-session timing and micro WER, never transcript content."""
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("wav", "archive", "small"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--mode", choices=("desktop", "candidate"))
    args = parser.parse_args()
    words = hard.clips.annotations(args.archive)
    if sf.info(str(args.wav)).samplerate != ba.TARGET_SR:
        parser.error("Expected 16 kHz")
    adapter = replay._warm_model(args.small)
    for split in (["full"] if args.full else ["hard", "held"]):
        for mode in ([args.mode] if args.mode else ["desktop", "candidate"]):
            rows = []
            for start in ([0] if args.full else hard.SPLITS[split]):
                with tempfile.TemporaryDirectory() as tmp, closing(ba.Storage(Path(tmp) / "bench.db")) as db:
                    wav = args.wav
                    if args.full:
                        ref = hard.asr_metrics._words(" ".join(w for _, w in words))
                    else:
                        ref = hard.clips.window(words, start)
                        n = ba.TARGET_SR * hard.clips.SECONDS
                        audio, rate = sf.read(str(wav), start=start * ba.TARGET_SR, frames=n, dtype="float32")
                        if audio.shape != (n,):
                            raise ValueError("Expected complete mono clip")
                        wav = Path(tmp) / "clip.wav"
                        sf.write(str(wav), audio, rate, subtype="FLOAT")
                    if not ref:
                        raise ValueError("Missing reference")
                    hyp, stats = asyncio.run(_run(replay._PacedWav(wav), adapter, db, mode))
                if args.full:
                    # Use the same traceback as the archived long-meeting comparison.
                    import score_ami
                    _, timed = score_ami.timed_reference(args.archive, "ES2002b")
                    diag = score_ami.overlap_diagnostics(timed, hyp)
                    rows.append(dict(words=len(ref), deletions=diag["overlap_deletions"]
                                     + diag["nonoverlap_deletions"], **diag))
                else:
                    rows.append(_score(ref, hyp))
                print(json.dumps(dict(split=split, mode=mode, start=start, **rows[-1], **stats)), flush=True)
            print(json.dumps(dict(split=split, mode=mode, totals=hard.aggregate(rows))), flush=True)


if __name__ == "__main__":
    main()
