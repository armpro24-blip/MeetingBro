r"""Replay a mono WAV once at capture speed. Keep segments.json private.

python scripts/benchmark_long_meeting.py meeting.wav --model-dir PATH_TO_SMALL --output-dir %TEMP%\run1
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import tempfile
import time
from collections import Counter
from contextlib import closing
from pathlib import Path

import numpy as np
import soundfile as sf

# Embedded Windows Python may not include the script directory.
sys.path.insert(0, str(Path(__file__).resolve().parent))
import benchmark_accuracy as ba
from meetingbro.audio.capture import AudioChunk, AudioSource, _resample_mono
from meetingbro.audio.vad import SileroSpeechDetector


class _PacedWav(AudioSource):
    sample_rate = ba.TARGET_SR

    def __init__(self, path: Path):
        self.path = path
        info = sf.info(str(path))
        if info.format not in {"WAV", "WAVEX", "RF64"} or info.channels != 1 or not info.frames:
            raise ValueError("Expected a nonempty mono WAV")
        self.duration = info.duration
        self.chunks = 0
        self.complete = False

    async def stream(self):
        with sf.SoundFile(str(self.path)) as wav:
            size = round(wav.samplerate * ba.PROFILE_CHUNK_SECONDS)
            self.cpu_start = time.process_time()
            self.start = time.monotonic()
            for block in wav.blocks(blocksize=size, dtype="float32"):
                samples = _resample_mono(block, wav.samplerate, self.sample_rate)
                end = wav.tell() / wav.samplerate
                # A microphone cannot deliver samples before they were captured.
                # Absolute deadlines avoid accumulating timer drift over an hour.
                await asyncio.sleep(max(0, self.start + end - time.monotonic()))
                self.chunks += 1
                yield AudioChunk(samples, self.sample_rate, end - len(block) / wav.samplerate)
            self.complete = wav.tell() == wav.frames


def _peak_rss_bytes() -> int:
    if sys.platform != "win32":
        import resource

        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024)

    import ctypes as ct

    class ProcessMemoryCounters(ct.Structure):
        _fields_ = [
            ("cb", ct.c_uint32), ("PageFaultCount", ct.c_uint32),
            ("PeakWorkingSetSize", ct.c_size_t), ("remaining", ct.c_size_t * 7),
        ]

    counters = ProcessMemoryCounters()
    counters.cb = ct.sizeof(counters)
    # Pseudo-handle for this process.
    if not ct.windll.psapi.GetProcessMemoryInfo(ct.c_void_p(-1), ct.byref(counters), counters.cb):
        raise ct.WinError()
    return counters.PeakWorkingSetSize


def _warm_model(directory: Path):
    for name in ("model.bin", "config.json", "tokenizer.json"):
        if not (directory / name).is_file():
            raise ValueError(f"Local faster-whisper-small directory missing {name}")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    adapter = ba.FasterWhisperAdapter(
        model_size=str(directory.resolve()), device="cpu", compute_type="int8", cpu_threads=4,
    )
    silence = np.zeros(ba.TARGET_SR, dtype=np.float32)
    SileroSpeechDetector().detect(silence, ba.TARGET_SR)
    adapter.transcribe(silence, ba.TARGET_SR, forced_language="en")
    if adapter._compute_type != "int8":
        raise RuntimeError("Whisper int8 unavailable")
    # Silence alone can skip the decoder when adapter VAD is enabled.
    warm, _ = adapter._model.transcribe(silence, language="en", beam_size=1, vad_filter=False)
    list(warm)
    return adapter


async def _replay(source: _PacedWav, adapter, storage):
    manager = ba.SessionManager(ba.SessionConfig(
        audio_source=source, audio_source_name="sample", asr=adapter, storage=storage,
        **ba._baseline_config(forced_language="en", fast_preview_enabled=True),
    ))
    errors = Counter()
    lags = []
    await manager.start()
    try:
        async for event in manager.events():
            if event.type == "transcript_segment":
                lags.append(time.monotonic() - source.start - event.payload["end_time"])
            elif event.type == "error":
                errors[event.payload["code"]] += 1
        await manager._task
    finally:
        await manager.stop()
    if not source.complete or errors["session_loop"] or errors["audio_source_crashed"]:
        raise RuntimeError("Replay did not finish")
    wall = time.monotonic() - source.start
    cpu = time.process_time() - source.cpu_start
    segments = [
        dict(start_time=s.start_time, end_time=s.end_time, text=s.text)
        for s in storage.list_segments(manager.meeting_id)
    ]
    state = manager._state
    return segments, {
        "duration_s": source.duration, "wall_s": wall, "cpu_s": cpu,
        "peak_rss_bytes": _peak_rss_bytes(),
        "chunks": source.chunks, "segments": len(segments),
        "formal_events": len(lags),
        "formal_emit_lag_s": {
            key: float(np.percentile(lags, p)) if lags else None
            for key, p in (("p50", 50), ("p95", 95), ("max", 100))
        },
        "preview_attempts": state.fast_preview_attempts,
        "preview_emitted": state.fast_preview_emitted,
        "preview_skipped": state.fast_preview_skipped,
        "source_drops": manager._audio_drop_total,
        "input_queue_drops": state.audio_input_queue_drop_total,
        "event_drops": manager._queue_drop_count,
        "errors_by_code": dict(errors),
    }


def main() -> None:
    """Write an aggregate summary and a separate private scoring file under TEMP."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wav", type=Path)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True, help="New directory under TEMP")
    args = parser.parse_args()
    output = args.output_dir.resolve()
    if Path(tempfile.gettempdir()).resolve() not in output.parents:
        parser.error("--output-dir must be under the system temporary directory")
    source = _PacedWav(args.wav)
    output.mkdir(mode=0o700)
    adapter = _warm_model(args.model_dir)
    with tempfile.TemporaryDirectory() as tmp, closing(ba.Storage(Path(tmp) / "bench.db")) as db:
        segments, stats = asyncio.run(_replay(source, adapter, db))
    for name, data in (("segments", segments), ("summary", stats)):
        with (output / f"{name}.json").open("x", encoding="utf-8") as file:
            json.dump(data, file, ensure_ascii=False, indent=2, allow_nan=False)
    print(json.dumps(stats, allow_nan=False))


if __name__ == "__main__":
    main()
