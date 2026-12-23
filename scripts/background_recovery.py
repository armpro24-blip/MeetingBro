"""Benchmark-only, append-only correction view over a paced formal event stream."""
import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import re
import time
from unittest.mock import patch

import numpy as np

from benchmark_public_meetings import RATE, _Trace, _matches, _score, bench


def _extension(language, original, decoded):
    # Require a unique matching suffix of the live segment in the re-decode.
    pattern = r"\w" if language == "zh" else r"\w+"
    words = re.findall(pattern, original.lower())
    if not words:
        return ""
    anchor = words[-4:]
    tokens = list(re.finditer(pattern, decoded))
    guesses = [m.group().lower() for m in tokens]
    ends = [i for i in range(len(anchor), len(tokens) + 1) if guesses[i-len(anchor):i] == anchor]
    if len(ends) != 1 or ends[0] == len(tokens):
        return ""
    return decoded[tokens[ends[0]].start():].strip()


def _percentiles(values):
    return dict(zip(("p50", "p95", "max"), np.percentile(values, [50, 95, 100]))) if values else None


def _delta(base, candidate):
    delta = [candidate[i] - base[i] for i in base.keys() & candidate.keys()]
    return dict(common=len(delta), gained=len(candidate) - len(delta), lost=len(base) - len(delta),
                later_over_block=sum(d > bench.ba.PROFILE_CHUNK_SECONDS for d in delta),
                common_delta_s=_percentiles(delta))


class _View:
    """One event loop owns every revision, including completion of worker jobs."""

    def __init__(self, executor, recover, language):
        self.executor = executor
        self.recover = recover
        self.language = language
        self.order = []
        self.pending = {}
        self.rows = {}
        self.jobs = []
        self.arrivals = []
        self.stale = self.dropped = self.decodes = 0
        self.miss = None

    def boundary(self, previous, current):
        self.miss = None if current is None else (previous, current)

    def formal(self, payload, start, elapsed):
        key, text = payload["id"], payload["text"]
        revision = self.rows[key] = [(text, elapsed)]
        candidate = self.pending.pop(key, None)
        if candidate is None or candidate[0] != text:
            return
        if sum(not task.done() for task in self.jobs) >= 2:
            self.dropped += 1
            return

        async def run():
            extra = await asyncio.get_running_loop().run_in_executor(
                self.executor, self.recover, self.language, *candidate)
            if extra is None:  # VAD did not confirm the miss
                return
            self.decodes += 1
            if not extra:
                return
            if self.rows.get(key) is not revision:  # even edit then restore is newer
                self.stale += 1
                return
            elapsed = time.monotonic() - start
            self.rows[key] = revision + [(extra, elapsed)]
            self.arrivals.append((elapsed, elapsed - revision[0][1]))

        self.jobs.append(asyncio.create_task(run()))

    async def replay(self, path, live, db):
        view = self

        class Session(bench.ba.SessionManager):
            async def _transcribe_window(self, loop, samples, sample_rate, **kwargs):
                selected = await super()._transcribe_window(loop, samples, sample_rate, **kwargs)
                self.tail = (selected[-1].text, samples, *view.miss) if selected and view.miss else None
                return selected

            async def _reconcile_preview_candidate(self, candidate_segments):
                if self.tail and candidate_segments:
                    last = candidate_segments[-1]
                    if last.text.endswith(self.tail[0]):
                        view.pending[last.id] = (last.text, *self.tail[1:])
                return await super()._reconcile_preview_candidate(candidate_segments)

        original = []
        with patch.object(bench.ba, "SessionManager", Session):
            hyp, stats = await bench._run(path, live, db, self.language, .30,
                                         arrivals=original, observer=self)
        start, cpu = time.monotonic(), time.process_time()
        await asyncio.gather(*self.jobs)
        stats.update(drain_s=time.monotonic() - start, drain_cpu_s=time.process_time() - cpu,
                     jobs=len(self.jobs), job_drops=self.dropped, stale=self.stale,
                     decodes=self.decodes, applied=len(self.arrivals),
                     during_live=sum(t <= stats["wall_s"] for t, _ in self.arrivals),
                     correction_arrivals_s=[t for t, _ in self.arrivals],
                     after_formal_s=_percentiles([d for _, d in self.arrivals]))
        edited = [part for key in self.order for part in self.rows[key]]
        return hyp, stats, original, edited


class Recovery:
    """Run one independent CPU decoder and a private recurrent VAD model."""

    def __init__(self, directory):
        from silero_vad import load_silero_vad

        self.detector = load_silero_vad(onnx=True)
        self.adapter = bench._warm_model(directory)

    def _recover(self, language, original, window, previous, current):
        from silero_vad import get_speech_timestamps

        spans = get_speech_timestamps(np.concatenate((previous, current)), self.detector,
                                      sampling_rate=RATE, threshold=.30, min_speech_duration_ms=120,
                                      min_silence_duration_ms=250, return_seconds=False)
        offset = len(previous)
        if not any(s["end"] - max(offset, s["start"]) >= round(.12 * RATE) for s in spans):
            return None
        segments = self.adapter.transcribe(np.concatenate((window, current)), RATE,
                                           forced_language=language)
        return _extension(language, original, " ".join(s.text for s in segments))

    def compare(self, path, live, language, reference, frames):
        """Score only after both replays, with no reference input to the worker."""
        base, candidate = _Trace(frames), _Trace(frames)
        baseline = []
        with closing(bench.ba.Storage(path.with_suffix(".base.db"))) as db, base.observe():
            text, stats = asyncio.run(bench._run(path, live, db, language, .30, arrivals=baseline))
        with (ThreadPoolExecutor(max_workers=1) as pool,
                closing(bench.ba.Storage(path.with_suffix(".async.db"))) as db):
            view = _View(pool, self._recover, language)
            with candidate.observe(boundary=view.boundary):
                hyp, concurrent, original, edited = asyncio.run(view.replay(path, live, db))
        matched = _matches(language, reference, baseline)
        return dict(
            baseline=dict(stats, **_score(language, reference, text)),
            live=dict(concurrent, **_score(language, reference, hyp),
                      **_delta(matched, _matches(language, reference, original))),
            edited=dict(**_score(language, reference, " ".join(t for t, _ in edited)),
                        **_delta(matched, _matches(language, reference, edited))),
            same_admission=np.array_equal(base.admitted, candidate.admitted),
            same_windows=len(base.inputs) == len(candidate.inputs) and all(
                np.array_equal(a[0], b[0]) for a, b in zip(base.inputs, candidate.inputs)),
            same_formals=[t for t, _ in baseline] == [t for t, _ in original])
