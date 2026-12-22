"""Compare formal decoding beams on short AMI ES2002b sessions, without changing preview."""
import argparse
import asyncio
from contextlib import closing
import json
from pathlib import Path
import sys
import tempfile
import time
from unittest.mock import patch

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent))
import benchmark_omissions as bench
from benchmark_long_meeting import ba, _warm_model
from asr_metrics import _words
from meetingbro.audio.vad import PreVadSegmenter
from score_ami import overlap_alignment, timed_reference


def _run(audio, adapter, beam, paced):
    # The CPU adapter creates a private model view per formal window.
    # Record the final pass (including any retry), never the shared preview.
    original = adapter.for_window
    windows = []
    retained = np.zeros(len(audio), dtype=bool)
    append = PreVadSegmenter._append_speech_samples

    def track(self, samples, start_time):
        i = round(start_time * 16000)
        retained[i:i + len(samples)] = True
        return append(self, samples, start_time)

    def instrument():
        view = original()
        if view._model is adapter._model:
            raise RuntimeError("Expected private CPU window view")
        view._beam_size = beam
        transcribe = view._model.transcribe
        decode = view.transcribe
        window = {}
        windows.append(window)

        def observe(audio, **kwargs):
            segments, info = transcribe(audio, **kwargs)
            window.update(audio=audio, kept=round(info.duration_after_vad * 16000))
            return segments, info

        def record(*args, **kwargs):
            segments = decode(*args, **kwargs)
            window["tokens"] = [w for s in segments for w in _words(s.text)]
            return segments

        view._model.transcribe = observe
        view.transcribe = record
        return view

    with (tempfile.TemporaryDirectory() as tmp,
          closing(ba.Storage(Path(tmp) / "run.db")) as db,
          patch.object(adapter, "for_window", instrument),
          patch.object(PreVadSegmenter, "_append_speech_samples", track)):
        cpu = time.process_time()
        hyp, times, _, stats = asyncio.run(bench.replay(audio, adapter, db, paced, 0.30))
        stats.update(cpu_s=time.process_time() - cpu)
    if not windows:
        raise RuntimeError("No formal windows")
    return windows, retained, hyp, times, stats


def main():
    """Report one JSON row per pair member. Lag uses common exact matches only."""
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("wav", "archive", "small"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--held", action="store_true", help="Pace disjoint overlap and control clips")
    args = parser.parse_args()
    import onnxruntime
    onnxruntime.disable_telemetry_events()
    _, words = timed_reference(args.archive, "ES2002b")
    adapter = _warm_model(args.small)
    for i, start in enumerate((2085, 1440) if args.held else (405, 420, 825, 780)):
        audio, rate = sf.read(str(args.wav), start=start * 16000, frames=240000, dtype="float32")
        ref = [w for w in words if start <= w.start < start + 15]
        if rate != 16000 or audio.shape != (240000,) or not ref:
            raise ValueError(f"Expected annotated 16 kHz mono clip at {start}")
        ends = [w.end - start for w in ref for _ in _words(w.text)]
        rows, delays = {}, {}
        for beam in ((2, 1) if i % 2 else (1, 2)):
            windows, retained, hyp, times, stats = _run(audio, adapter, beam, args.held)
            inputs = [(w["audio"].tobytes(), w["kept"]) for w in windows]
            if rows and inputs != previous:
                raise RuntimeError(f"Unmatched formal inputs at {start}")
            previous = inputs
            raw = [t for w in windows for t in w["tokens"]]
            matches = {}
            saved = overlap_alignment(ref, hyp, matches=matches)
            delays[beam] = {k: times[j] - ends[k] for k, j in matches.items()
                            if 0 < ends[k] <= 15 and times[j] >= ends[k]}
            incomplete = sum(len(_words(w.text)) for w in ref if w.end > start + 15 or
                             not retained[round((w.start-start)*rate):round((w.end-start)*rate)].all())
            rows[beam] = dict(start=start, beam=beam, **stats, incomplete_tokens=incomplete,
                              retained_frames=int(retained.sum()),
                              formal_frames=sum(len(w["audio"]) for w in windows),
                              internal_frames=sum(w["kept"] for w in windows),
                              raw=overlap_alignment(ref, raw), saved=saved, unchanged=raw == hyp)
        common = delays[1].keys() & delays[2].keys()
        for beam, row in rows.items():
            if args.held and common:
                row.update(timed=len(common), lag_p50_p95_s=np.percentile(
                    [delays[beam][k] for k in common], [50, 95]).tolist())
            print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
