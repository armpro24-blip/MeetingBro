"""Offline ES2002b comparison. Supply Mix-Headset WAV, manual ZIP and local model dirs."""
import argparse
import asyncio
from contextlib import closing
import json
from pathlib import Path
import sys
import tempfile
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ami_hard_clips as clips
import asr_metrics

SPLITS = {
    "hard": (495, 465),
    "held": clips.HELD_OUT,
    "extra": (930, 1050, 1140, 1320, 1440, 1560, 1680, 1980),
}
RAW_MODES = ("standalone", "raw-whisper")


def aggregate(rows):
    """Micro WER without allowing edits across clip boundaries."""
    totals = {key: sum(row[key] for row in rows) for key in rows[0]}
    totals["wer"] = totals["edits"] / totals["words"]
    return totals


async def _session(samples, whisper, qwen, mode, db):
    import benchmark_accuracy as ba
    from meetingbro.audio.capture import AudioChunk

    paced = not mode.startswith("offline")
    preview = qwen if mode == "enhanced" else None
    cap = {"offline6": 6, "offline8": 8}.get(mode, 4)

    class Source(ba.AudioSource):
        sample_rate = ba.TARGET_SR

        async def stream(self):
            size = round(ba.PROFILE_CHUNK_SECONDS * self.sample_rate)
            start = time.monotonic()
            for i in range(0, len(samples), size):
                block = samples[i:i + size]
                if paced:
                    await asyncio.sleep(max(0, start + (i + len(block)) / self.sample_rate
                                            - time.monotonic()))
                yield AudioChunk(block.copy(), self.sample_rate, i / self.sample_rate)

    config = ba._baseline_config(
        # Match benchmark_long_meeting for balanced; desktop disables shared preview.
        forced_language="en", fast_preview_enabled=mode in ("balanced", "enhanced"),
        preview_asr=preview, preview_asr_backend_name="qwen3" if preview else "shared",
        preview_asr_device="cpu" if preview else None, pre_vad_max_segment_seconds=cap,
    )
    if not paced:
        # A burst is deliberate, not a slow decoder. Avoid artificial pressure or warnings.
        config.update(audio_input_queue_max_seconds=clips.SECONDS + 1,
                      audio_input_queue_warning_seconds=clips.SECONDS + 1,
                      resource_pressure_backlog_seconds=clips.SECONDS + 1,
                      resource_critical_backlog_seconds=clips.SECONDS + 2)
    manager = ba.SessionManager(ba.SessionConfig(
        audio_source=Source(), audio_source_name="sample", asr=whisper, storage=db, **config))
    safeguards = 0
    await manager.start()
    try:
        async for event in manager.events():
            if event.type == "error":
                if event.payload["code"] != "asr_safeguard":
                    raise RuntimeError(event.payload["code"])
                safeguards += 1
        await manager._task
    finally:
        await manager.stop()
    state = manager._state
    if preview and (manager._preview_asr_disabled or not state.fast_preview_attempts):
        raise RuntimeError("Qwen3 preview failed or was not exercised")
    segments = sorted(db.list_segments(manager.meeting_id), key=lambda s: s.start_time)
    return segments, dict(source_drops=manager._audio_drop_total,
                          input_drops=state.audio_input_queue_drop_total,
                          event_drops=manager._queue_drop_count, safeguards=safeguards,
                          preview_attempts=state.fast_preview_attempts,
                          preview_skips=state.fast_preview_skipped)


def _raw(mode, samples, rate, whisper, qwen):
    adapter = {"standalone": qwen, "raw-whisper": whisper}[mode]
    return adapter.transcribe(samples, rate, forced_language="en")


def _measure(mode, samples, ref, whisper, qwen):
    import benchmark_accuracy as ba

    if mode in RAW_MODES:
        cpu, wall = time.process_time(), time.monotonic()
        segments = _raw(mode, samples, ba.TARGET_SR, whisper, qwen)
        stats = dict(cpu_s=time.process_time() - cpu, wall_s=time.monotonic() - wall)
    else:
        with tempfile.TemporaryDirectory() as tmp, closing(ba.Storage(Path(tmp) / "bench.db")) as db:
            cpu, wall = time.process_time(), time.monotonic()
            segments, stats = asyncio.run(_session(samples, whisper, qwen, mode, db))
            stats.update(cpu_s=time.process_time() - cpu, wall_s=time.monotonic() - wall)
    hyp = asr_metrics._words(" ".join(s.text for s in segments))
    return dict(words=len(ref), edits=asr_metrics.edit_distance(ref, hyp), **stats)


def main():
    """Run fixed comparisons; stdout contains metrics only."""
    from benchmark_long_meeting import _warm_model, ba
    from meetingbro.asr import Qwen3ASRAdapter
    import soundfile as sf

    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("wav", "archive", "small", "qwen"):
        parser.add_argument(name, type=Path)
    modes = ("enhanced", "balanced", "desktop", "offline4", "offline8", *RAW_MODES)
    parser.add_argument("--split", choices=SPLITS, help="Defaults to hard and held; extra is raw only")
    parser.add_argument("--modes", nargs="+", choices=modes)
    args = parser.parse_args()
    if args.split == "extra":
        modes = RAW_MODES
        if args.modes and not set(args.modes) <= set(modes):
            parser.error("extra supports only standalone and raw-whisper")
    words = clips.annotations(args.archive)
    whisper = _warm_model(args.small)
    qwen = Qwen3ASRAdapter(model_dir=args.qwen, max_total_len=256, max_new_tokens=96)
    qwen.prewarm()
    for split in ([args.split] if args.split else ("hard", "held")):
        starts = SPLITS[split]
        for mode in args.modes or modes:
            rows = []
            for start in starts:
                n = clips.SECONDS * ba.TARGET_SR
                samples, rate = sf.read(str(args.wav), start=start * ba.TARGET_SR,
                                        frames=n, dtype="float32")
                ref = clips.window(words, start)
                if rate != ba.TARGET_SR or samples.shape != (n,) or not ref:
                    raise ValueError(f"Expected annotated 16 kHz mono clip at {start}")
                rows.append(_measure(mode, samples, ref, whisper, qwen))
            totals = aggregate(rows)
            print(json.dumps(dict(split=split, mode=mode, totals=totals,
                                  clips=dict(zip(starts, rows)))), flush=True)


if __name__ == "__main__":
    main()
