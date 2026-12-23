"""Benchmark-only, append-only correction view over a paced formal event stream."""
import asyncio
from collections import Counter
import math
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


class _Admission:
    """Sample idle logical CPUs over the live decode, within process affinity."""

    def __init__(self):
        import psutil

        self.cpus = psutil.Process().cpu_affinity()
        self.usage = psutil.cpu_percent

    def begin(self):
        self.usage(percpu=True)

    def reject(self, session, logprob):
        if logprob is None or not math.isfinite(logprob):
            return "unknown_confidence"
        # Adapter's confidence midpoint, before its fallback for missing scores.
        if logprob >= -0.7:
            return "confident"
        state, cfg = session._state, session._cfg
        if session._asr_safeguard_active():
            return "safeguard"
        if state.audio_input_backlog_seconds > cfg.fast_preview_max_backlog_seconds:
            return "backlog"
        rtf = state.asr_realtime_factor
        if rtf is None or not 0 <= rtf <= cfg.fast_preview_max_asr_realtime_factor:
            return "live_rtf"
        busy = self.usage(percpu=True)
        if sum(1 - busy[i] / 100 for i in self.cpus) < 4:  # _warm_model threads
            return "cpu"
        return None


class _View:
    """One event loop owns every revision, including completion of worker jobs."""

    def __init__(self, executor, recover, language, admission=None):
        self.admission = admission
        self.rejected = Counter()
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
        outstanding = sum(not task.done() for task in self.jobs)
        if self.admission:
            *candidate, logprob = candidate
            reason = "busy" if outstanding else self.admission.reject(self.session, logprob)
            if reason:
                self.rejected[reason] += 1
                self.dropped += 1
                return
        elif outstanding >= 2:
            self.rejected["busy"] += 1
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
                if view.admission:
                    view.session = self
                    view.admission.begin()
                selected = await super()._transcribe_window(loop, samples, sample_rate, **kwargs)
                self.tail = (selected[-1].text, samples, *view.miss) if selected and view.miss else None
                if view.admission and self.tail:
                    self.tail += (selected[-1].avg_logprob,)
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
                     rejected=dict(self.rejected),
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

    def compare(self, path, live, language, reference, frames, *, admission=False):
        """Score only after all replays, with no reference input to the worker."""
        base = _Trace(frames)
        baseline = []
        with closing(bench.ba.Storage(path.with_suffix(".base.db"))) as db, base.observe():
            text, stats = asyncio.run(bench._run(path, live, db, language, .30, arrivals=baseline))

        def replay(name, gate):
            trace = _Trace(frames)
            with (ThreadPoolExecutor(max_workers=1) as pool,
                  closing(bench.ba.Storage(path.with_suffix(f".{name}.db"))) as db):
                view = _View(pool, self._recover, language, gate)
                with trace.observe(boundary=view.boundary):
                    return trace, asyncio.run(view.replay(path, live, db))

        ungated = replay("async", None)
        if admission:
            gated = replay("gated", _Admission())
        matched = _matches(language, reference, baseline)

        def report(trace, result):
            hyp, concurrent, original, edited = result
            return dict(
                live=dict(concurrent, **_score(language, reference, hyp),
                          **_delta(matched, _matches(language, reference, original))),
                edited=dict(**_score(language, reference, " ".join(t for t, _ in edited)),
                            **_delta(matched, _matches(language, reference, edited))),
                same_admission=np.array_equal(base.admitted, trace.admitted),
                same_windows=len(base.inputs) == len(trace.inputs) and all(
                    np.array_equal(a[0], b[0]) for a, b in zip(base.inputs, trace.inputs)),
                same_formals=[t for t, _ in baseline] == [t for t, _ in original])

        row = dict(baseline=dict(stats, **_score(language, reference, text)), **report(*ungated))
        if admission:
            row["gated"] = report(*gated)
            for key, before, after in zip(("live", "edited"), ungated[1][2:], gated[1][2:]):
                row["gated"][key]["vs_ungated"] = _delta(
                    _matches(language, reference, before), _matches(language, reference, after))
        return row
