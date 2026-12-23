"""Audit local public recordings, or pass --small DIR for paced formal ASR."""
import argparse
import asyncio
from contextlib import closing, contextmanager, nullcontext
from copy import copy
import hashlib
import io
import json
from pathlib import Path
import re
import tempfile
import time
from unittest.mock import patch

import numpy as np
import soundfile as sf

import benchmark_multilingual as bench
from meetingbro.session import manager
from meetingbro.audio.vad import SpeechSpan

RATE = 16000
DIGESTS = {
    "zh.flac": "2a6645787384a1eeac7d72aacf041fdd2861f57e257e92ffc13ada0e0e3eecd7",
    "zh.TextGrid": "a7e060c87f76f6ad51ca1bcd6ae7243942757f25bdcbfc9a628c552d03dcbc4c",
    "de.parquet": "68387a47bab5c84f98f4ec8373cba1266653befbf4056e27eccb64c2e2956f9e",
}


def _intervals(text: str):
    intervals = re.findall(r'xmin = ([\d.]+)\s+xmax = ([\d.]+)\s+text = "(.*)"', text)
    if len(intervals) != text.count('text = "'):
        raise ValueError("Unexpected TextGrid format")
    turns = []
    for start, end, label in intervals:
        if float(start) < 106 and label:
            if float(end) > 106:
                raise ValueError("Clipped reference")
            label = label.replace("<sil>", "").replace("<%>", "")
            if label.strip():
                turns.append((float(start), float(end), label))
    return sorted(turns, key=lambda t: t[0])


def _mandarin(text: str) -> str:
    return "".join(label for _, _, label in _intervals(text))


def _german(rows):
    audio, refs = [], []
    for row in rows:
        if not row["is_gold_transcript"] or not row["normalized_text"].strip():
            raise ValueError("Missing German gold reference")
        samples, rate = sf.read(io.BytesIO(row["audio"]["bytes"]), dtype="float32")
        if rate != RATE or samples.ndim != 1 or not samples.size:
            raise ValueError("Expected 16 kHz mono German speech")
        # Direct FLOAT-to-int reads round unscaled values to 0 or +/-1.
        pcm = np.clip(np.rint(samples * 32768), -32768, 32767).astype("int16")
        if not pcm.any():
            raise ValueError("Silent German clip")
        audio.append(pcm)
        refs.append(row["normalized_text"])
    return np.concatenate(audio), " ".join(refs)


def _cases(data: Path, ami: Path, held: bool = False):
    import pyarrow.parquet as pq

    for name, digest in DIGESTS.items():
        with (data / name).open("rb") as stream:
            h = hashlib.sha256()
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                h.update(chunk)
            if h.hexdigest() != digest:
                raise ValueError(f"Wrong source bytes: {name}")

    samples, rate = sf.read(data / "zh.flac", frames=106 * RATE, dtype="int16")
    if rate != RATE or samples.shape != (106 * RATE, 8):
        raise ValueError("Incomplete AISHELL-4 excerpt")
    yield "zh", samples[:, 0], _mandarin((data / "zh.TextGrid").read_text(encoding="utf-8"))

    fixture, = json.loads((ami / "manifest.json").read_text(encoding="utf-8"))["fixtures"]
    samples, rate = sf.read(ami / "ami_en2002a_excerpt.wav", dtype="int16")
    if fixture["id"] != "ami_en2002a" or rate != RATE or samples.shape != (120 * RATE,):
        raise ValueError("Expected AMI EN2002a excerpt")
    yield "en", samples, fixture["ground_truth"]

    rows = next(pq.ParquetFile(data / "de.parquet").iter_batches(batch_size=16)).to_pylist()
    yield "de", *_german(rows[12:16] if held else rows[:12])


class _Lookback:
    """Retry missed blocks with left context, admitting only current samples."""

    def __init__(self, detector):
        self.detector = detector
        self.previous = None

    def detect(self, samples, sample_rate):
        previous, self.previous = self.previous, samples
        spans = self.detector.detect(samples, sample_rate)
        if spans or previous is None:
            return spans
        return self.retry(previous, samples, sample_rate)

    def retry(self, previous, samples, sample_rate):
        offset = len(previous)
        joined = np.concatenate((previous, samples))
        # Require the usual 120 ms minimum inside this block, beyond edge padding.
        return [SpeechSpan(max(0, span.start_frame - offset), span.end_frame - offset)
                for span in self.detector.detect(joined, sample_rate)
                if span.end_frame - max(offset, span.start_frame) >= round(.12 * sample_rate)]


class _Trace:
    """Observe one serial replay. Keep text in memory only for scoring."""

    def __init__(self, frames: int):
        self.admitted = np.zeros(frames, dtype=bool)
        self.windows = []
        self.inputs = []
        self.stages = {"first": [], "selected": [], "screened": []}

    @contextmanager
    def observe(self, lookback=False, *, supplement=False, boundary=None):
        trace = self

        class Segmenter(manager.PreVadSegmenter):
            def __init__(self, **kwargs):
                super().__init__(**kwargs)
                self.previous = None
                if lookback:
                    self._detector = _Lookback(self._detector)

            def push(self, chunk):
                if boundary is not None:
                    boundary(None, None)
                self.admitted_current = False
                out = super().push(chunk)
                if not supplement and boundary is None:
                    return out
                previous, self.previous = self.previous, chunk.samples
                # Only extend a baseline silence flush triggered by a missed block.
                if previous is None or not out or not self.silence_boundary or self.admitted_current:
                    return out
                if boundary is not None:
                    boundary(previous, chunk.samples)
                    return out
                spans = _Lookback(self._detector).retry(previous, chunk.samples, self._sample_rate)
                if spans:
                    left = max(0, spans[0].start_frame - self._pre_speech_pad_frames)
                    right = min(len(chunk.samples), spans[-1].end_frame + self._post_speech_pad_frames)
                    if len(out[-1].samples) + right - left <= self._max_segment_seconds * self._sample_rate:
                        out[-1].samples = np.concatenate((out[-1].samples, chunk.samples[left:right]))
                        start = round(chunk.start_time * self._sample_rate)
                        trace.admitted[start + left:start + right] = True
                return out

            def _append_speech_samples(self, samples, start_time):
                self.admitted_current = True
                # Before concatenation: the flushed chunk can bridge real gaps.
                start = round(start_time * self._sample_rate)
                trace.admitted[start:start + len(samples)] = True
                return super()._append_speech_samples(samples, start_time)

        class Session(bench.ba.SessionManager):
            def _log_retry_outcome(self, realtime_segments, retry_segments):
                self.first = realtime_segments
                super()._log_retry_outcome(realtime_segments, retry_segments)

            async def _transcribe_window(self, loop, samples, sample_rate, **kwargs):
                trace.inputs.append((samples, kwargs["forced_language"], kwargs["prompt"]))
                self.first = None
                selected = await super()._transcribe_window(loop, samples, sample_rate, **kwargs)
                first = selected if self.first is None else self.first
                screened = [s for s in selected if not self._is_pure_filler(s.text, s.language)
                            and self._classify_asr_segment(s) == "keep"]
                trace.stages["first"].extend(s.text for s in first)
                trace.stages["selected"].extend(s.text for s in selected)
                trace.stages["screened"].extend(s.text for s in screened)
                trace.windows.append(dict(seconds=len(samples) / sample_rate,
                                          retry=self.first is not None, first=len(first),
                                          selected=len(selected), screened=len(screened)))
                return selected

        with patch.object(manager, "PreVadSegmenter", Segmenter), patch.object(
                bench.ba, "SessionManager", Session):
            yield

    def control(self, adapter, language, ref):
        # Replay the exact conditioned inputs after timing ends, including empty results.
        from faster_whisper.vad import VadOptions, get_speech_timestamps

        opts = VadOptions(threshold=adapter._vad_threshold,
                          min_speech_duration_ms=adapter._vad_min_speech_ms,
                          min_silence_duration_ms=adapter._vad_min_silence_ms,
                          speech_pad_ms=adapter._vad_speech_pad_ms)
        plain = copy(adapter)
        plain._model = copy(adapter._model)

        def decode(samples, **kwargs):
            kwargs["vad_filter"] = False
            return adapter._model.transcribe(samples, **kwargs)

        plain._model.transcribe = decode
        text = []
        start = time.process_time()
        for window, (samples, forced, prompt) in zip(self.windows, self.inputs, strict=True):
            spans = get_speech_timestamps(samples, opts)
            window["inner_s"] = sum(s["end"] - s["start"] for s in spans) / RATE
            segments = plain.transcribe(samples, RATE, forced_language=forced, initial_prompt=prompt)
            text.extend(s.text for s in segments)
        return dict(cpu_s=time.process_time() - start, **_score(language, ref, " ".join(text)))

    def coverage(self, samples, intervals):
        active = np.zeros(len(samples), dtype=np.int16)
        for start, end in intervals:
            active[round(start * RATE):round(end * RATE)] += 1
        result = {}
        for name, mask in (("single", active == 1), ("overlap", active > 1)):
            excluded = samples[mask & ~self.admitted].astype(float)
            result[name] = dict(annotated_s=int(mask.sum()) / RATE,
                                excluded_s=len(excluded) / RATE,
                                excluded_rms=float(np.sqrt(np.mean(excluded ** 2))) / 32768
                                if excluded.size else None)
        return result

    def report(self, language, ref):
        return dict(windows=self.windows, admitted_s=int(self.admitted.sum()) / RATE,
                    stages={name: _score(language, ref, " ".join(text))
                            for name, text in self.stages.items()})


def _score(language, ref, hyp):
    scores = bench.score(language, ref, hyp)
    scores["substitutions"] = scores["errors"] - scores["insertions"] - scores["deletions"]
    return scores


def _matches(language, reference, arrivals):
    """Align persisted units to reference positions with the benchmark edit cost."""
    units = bench.ba.asr_metrics._chars if language == "zh" else bench.ba.asr_metrics._words
    ref = units(reference)
    hyp = [(token, t) for text, t in arrivals for token in units(text)]
    costs = [[(j, 0) for j in range(len(hyp) + 1)]]
    for i, word in enumerate(ref, 1):
        prev, row = costs[-1], [(i, i)]
        for j, (guess, _) in enumerate(hyp, 1):
            sub, d = prev[j - 1]
            delete, dd = prev[j]
            insert, di = row[-1]
            row.append(min((sub + (word != guess), d), (delete + 1, dd + 1), (insert + 1, di)))
        costs.append(row)

    matches = {}
    i, j = len(ref), len(hyp)
    while i and j:
        same = ref[i - 1] == hyp[j - 1][0]
        sub, d = costs[i - 1][j - 1]
        delete, dd = costs[i - 1][j]
        if costs[i][j] == (sub + (not same), d):
            if same:
                matches[i - 1] = hyp[j - 1][1]
            i, j = i - 1, j - 1
        elif costs[i][j] == (delete + 1, dd + 1):
            i -= 1
        else:
            j -= 1
    return matches


def _compare(path, adapter, language, ref, frames):
    results, matched = {}, []
    for mode in ("baseline", "supplement"):
        trace = _Trace(frames)
        arrivals = []
        with closing(bench.ba.Storage(path.with_suffix(f".{mode}.db"))) as db, (
                trace.observe(supplement=mode == "supplement")):
            hyp, stats = asyncio.run(bench._run(path, adapter, db, language, 0.30, arrivals=arrivals))
        results[mode] = dict(stats, **_score(language, ref, hyp),
                             admitted_s=int(trace.admitted.sum()) / RATE, windows=len(trace.windows))
        matched.append(_matches(language, ref, arrivals))
    base, candidate = matched
    delta = [candidate[i] - base[i] for i in base.keys() & candidate.keys()]
    results.update(common=len(delta), gained=len(candidate) - len(delta), lost=len(base) - len(delta),
                   later=sum(d > 0 for d in delta),
                   later_over_block=sum(d > bench.ba.PROFILE_CHUNK_SECONDS for d in delta),
                   common_delta_s=dict(zip(("p50", "p95", "max"), np.percentile(delta, [50, 95, 100])))
                   if delta else None)
    return results


def main():
    """Report input identities and optional scores without exporting speech or text."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("ami", type=Path)
    parser.add_argument("--small", type=Path)
    parser.add_argument("--trace", action="store_true", help="Report stage scores and pre-VAD coverage")
    parser.add_argument("--lookback", action="store_true", help="Retry missed pre-VAD blocks with left context")
    parser.add_argument("--compare", action="store_true", help="Pair baseline with silence-flush supplement")
    parser.add_argument("--background", action="store_true", help="Pair live replay with async corrections")
    parser.add_argument("--admission", action="store_true", help="Add gated replay to --background")
    parser.add_argument("--held", action="store_true", help="Score only German rows 12 through 15")
    args = parser.parse_args()
    if args.admission and not args.background:
        parser.error("--admission requires --background")
    if args.background and (not args.small or args.trace or args.compare):
        parser.error("--background requires --small and excludes --trace and --compare")
    if args.compare and (not args.small or args.trace):
        parser.error("--compare requires --small and excludes --trace")
    if args.lookback and not args.trace:
        parser.error("--lookback requires --trace")
    if args.trace and not args.small:
        parser.error("--trace requires --small")
    cases = list(_cases(args.data, args.ami, args.held))
    if args.held:
        cases = cases[-1:]
    if args.small:
        import onnxruntime
        onnxruntime.disable_telemetry_events()
        adapter = bench._warm_model(args.small)
    if args.background:
        from background_recovery import Recovery
        recovery = Recovery(args.small)
    with tempfile.TemporaryDirectory() as tmp:
        for language, samples, ref in cases:
            identity = hashlib.sha256(samples.astype("<i2").tobytes() + ref.encode()).hexdigest()
            score = bench.score(language, ref, ref)
            row = dict(language=language, input_sha256=identity, duration_s=len(samples) / RATE,
                       metric=score["metric"], reference_units=score["reference_units"])
            if args.small:
                path = Path(tmp) / f"{language}.wav"
                sf.write(path, samples, RATE)
                if args.background:
                    row.update(recovery.compare(path, adapter, language, ref, len(samples), admission=args.admission))
                    print(json.dumps(row), flush=True)
                    continue
                if args.compare:
                    row.update(_compare(path, adapter, language, ref, len(samples)))
                    print(json.dumps(row), flush=True)
                    continue
                trace = _Trace(len(samples)) if args.trace else None
                with closing(bench.ba.Storage(path.with_suffix(".db"))) as db, (
                        trace.observe(args.lookback) if trace else nullcontext()):
                    hyp, stats = asyncio.run(bench._run(path, adapter, db, language, 0.30))
                row.update(stats)
                row.update(_score(language, ref, hyp))
                if trace:
                    row.update(lookback=args.lookback, held=args.held)
                    if not args.lookback and not args.held:
                        row["no_inner_vad"] = trace.control(adapter, language, ref)
                    row.update(trace.report(language, ref))
                    if language == "zh":
                        turns = _intervals((args.data / "zh.TextGrid").read_text(encoding="utf-8"))
                        row["coverage"] = trace.coverage(samples, [(a, b) for a, b, _ in turns])
                    elif language == "en":
                        fixture, = json.loads((args.ami / "manifest.json").read_text(encoding="utf-8"))["fixtures"]
                        row["coverage"] = trace.coverage(samples, [
                            (t["start"], t["end"]) for t in fixture["speaker_turns"]])
            print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
