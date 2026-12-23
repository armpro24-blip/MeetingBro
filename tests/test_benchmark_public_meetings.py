import asyncio
import io
from pathlib import Path
import sys
import unittest

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from benchmark_public_meetings import RATE, _Lookback, _Trace, _german, _mandarin, _matches, bench, manager
from meetingbro.audio.vad import SpeechSpan
from meetingbro.audio.capture import AudioChunk
from meetingbro.asr.base import ASRSegment


class PublicMeetingTests(unittest.TestCase):
    def test_tier_order_markers_and_cut(self):
        grid = '\n'.join(f'xmin = {a}\nxmax = {b}\ntext = "{label}"'
                         for a, b, label in [(3, 5, "B<sil>"), (1, 4, "<%>A"), (106, 107, "C")])
        self.assertEqual(_mandarin(grid), "AB")
        with self.assertRaisesRegex(ValueError, "Clipped"):
            _mandarin('xmin = 105\nxmax = 107\ntext = "C"')

    def test_gold_audio_and_text_stay_in_order(self):
        rows = []
        for n, word in enumerate(("eins", "zwei"), 1):
            audio = io.BytesIO()
            sf.write(audio, np.array([n / 4], dtype="float32"), 16000, format="WAV", subtype="FLOAT")
            rows.append(dict(audio={"bytes": audio.getvalue()}, normalized_text=word,
                             is_gold_transcript=True))
        samples, ref = _german(rows)
        self.assertEqual(samples.tolist(), [8192, 16384])
        self.assertEqual(ref, "eins zwei")
        rows[1]["is_gold_transcript"] = False
        with self.assertRaisesRegex(ValueError, "gold"):
            _german(rows)

    def test_vad_gap_before_concatenation(self):
        class Detector:
            def detect(self, samples, rate):
                return [SpeechSpan(0, len(samples))] if samples.any() else []

        trace = _Trace(3 * RATE)
        samples = np.full(3 * RATE, 16384, dtype="int16")
        samples[RATE:2 * RATE] = 0
        with trace.observe():
            vad = manager.PreVadSegmenter(sample_rate=RATE, detector=Detector(),
                                          trailing_silence_seconds=2)
            for i, block in enumerate(np.split(samples, 3)):
                self.assertEqual(vad.push(AudioChunk(block, RATE, i)), [])
            self.assertEqual(len(vad.finish()[0].samples), 2 * RATE)
        result = trace.coverage(samples, [(0, 3), (1, 2)])
        self.assertEqual(result["overlap"], dict(annotated_s=1, excluded_s=1, excluded_rms=0))
        self.assertEqual(result["single"]["excluded_s"], 0)

    def test_retry_replaces_first_decode_before_screening(self):
        class Adapter:
            def transcribe(self, samples, rate, *, quality_preset, **kwargs):
                if quality_preset == "realtime":
                    return [ASRSegment(0, 1, "wrong", "en", .1, -2, .9)]
                return [ASRSegment(0, .5, "correct", "en", .9),
                        ASRSegment(.5, 1, "extra", "en", .1, -2, .9, 3)]

        async def decode():
            cfg = bench.ba.SessionConfig(audio_source=None, storage=None, asr=Adapter(),
                                         **bench.ba._baseline_config(asr_retry_enabled=True))
            session = bench.ba.SessionManager(cfg)
            with session._asr_executor:
                return await session._transcribe_window(
                    asyncio.get_running_loop(), np.ones(RATE), RATE, prompt=None, forced_language="en")

        trace = _Trace(RATE)
        original = bench.ba.SessionManager
        with trace.observe():
            self.assertEqual(len(asyncio.run(decode())), 2)
        self.assertIs(bench.ba.SessionManager, original)
        result = trace.report("en", "correct")
        self.assertNotIn("wrong", str(result))
        stages = result["stages"]
        self.assertEqual(stages["first"]["substitutions"], 1)
        self.assertEqual(stages["selected"]["insertions"], 1)
        self.assertEqual(stages["screened"]["errors"], 0)

    def test_lookback_uses_previous_block_only_as_context(self):
        class Detector:
            def detect(self, samples, rate):
                if len(samples) == RATE:
                    return [SpeechSpan(0, RATE)] if samples.any() else []
                return [SpeechSpan(0, RATE), SpeechSpan(RATE - 100, RATE + extent)]

        block = np.ones(RATE)
        for extent in (1919, 1920):
            with self.subTest(extent=extent):
                detector = _Lookback(Detector())
                self.assertEqual(detector.detect(block, RATE), [SpeechSpan(0, RATE)])
                expected = [] if extent < 1920 else [SpeechSpan(0, 1920)]
                self.assertEqual(detector.detect(np.zeros(RATE), RATE), expected)
                self.assertEqual(detector.detect(block, RATE), [SpeechSpan(0, RATE)])

    def test_supplement_keeps_flush_and_never_replays_previous_block(self):
        class Detector:
            def detect(self, samples, rate):
                return [SpeechSpan(0, len(samples))] if samples[0] == 1 else []

        for supplement, cap, length in [(False, 2, RATE), (True, 2, 2 * RATE), (True, 1.5, RATE)]:
            with self.subTest(supplement=supplement, cap=cap):
                trace = _Trace(3 * RATE)
                with trace.observe(supplement=supplement):
                    vad = manager.PreVadSegmenter(sample_rate=RATE, detector=Detector(),
                                                  max_segment_seconds=cap)
                    blocks = [AudioChunk(np.full(RATE, n, dtype="float32"), RATE, n - 1)
                              for n in (1, 2, 3)]
                    self.assertEqual(vad.push(blocks[0]), [])
                    flushed, = vad.push(blocks[1])
                    self.assertTrue(vad.silence_boundary)
                    self.assertEqual(flushed.start_time, 0)
                    np.testing.assert_array_equal(flushed.samples, np.repeat([1, 2], RATE)[:length])
                    self.assertEqual(trace.admitted.sum(), length)
                    self.assertEqual(vad.push(blocks[2]), [])
                    self.assertEqual(vad.finish(), [])

    def test_arrival_alignment_uses_reference_positions_and_edit_ties(self):
        self.assertEqual(_matches("en", "one two three four", [("One", 2), ("THREE!", 7)]),
                         {0: 2, 2: 7})
        # Two substitutions beat a tied deletion and insertion.
        self.assertEqual(_matches("de", "eins zwei", [("zwei eins", 5)]), {})
        self.assertEqual(_matches("zh", "ABC", [("AB", 1), ("XC", 4)]), {0: 1, 1: 1, 2: 4})


class BackgroundTests(unittest.TestCase):
    def test_anchor(self):
        from background_recovery import _extension

        self.assertEqual(_extension("zh", "早上", "早上，好！"), "好！")
        self.assertEqual(_extension("de", "Ein.", "ein Wort."), "Wort.")
        for retry in ("nothing here", "one,", "one two one three"):
            self.assertEqual(_extension("en", "one", retry), "")

    def test_busy_worker_newer_edit_and_overload(self):
        from concurrent.futures import ThreadPoolExecutor
        import threading
        import time
        from background_recovery import _View

        release = threading.Event()

        async def run(pool):
            loop = asyncio.get_running_loop()
            started = asyncio.Event()

            def recover(language, text):
                loop.call_soon_threadsafe(started.set)
                self.assertTrue(release.wait(3))
                return "extra"

            view = _View(pool, recover, "en")
            start = time.monotonic()

            def send(key, text):
                view.formal(dict(id=key, text=text), start, time.monotonic() - start)

            view.pending = {i: ("first",) for i in range(3)}
            send(0, "first")
            await asyncio.wait_for(started.wait(), 2)
            send(0, "newer")
            send(1, "first")
            send(2, "first")
            self.assertEqual(view.dropped, 1)
            release.set()
            await asyncio.wait_for(asyncio.gather(*view.jobs), 2)
            self.assertEqual(view.stale, 1)
            self.assertEqual([t for t, _ in view.rows[0]], ["newer"])
            self.assertEqual([t for t, _ in view.rows[1]], ["first", "extra"])
            self.assertEqual(len(view.arrivals), 1)

        with ThreadPoolExecutor(max_workers=1) as pool:
            asyncio.run(run(pool))

    def test_pair_keeps_live_windows_and_delivers_only_recovered_suffix(self):
        from tempfile import TemporaryDirectory
        import time
        from unittest.mock import patch
        from background_recovery import Recovery
        from meetingbro.audio.vad import SileroSpeechDetector

        class Live:
            def transcribe(self, samples, rate, **kwargs):
                return [ASRSegment(0, 1.4, "Hello.", "en", .99)]

        class Background:
            def transcribe(self, samples, rate, **kwargs):
                self.length = len(samples)
                return [ASRSegment(0, 2, "Hello world.", "en", .99)]

        async def stream(source):
            source.start, source.cpu_start = time.monotonic(), time.process_time()
            for i in range(3):
                samples = np.full(12000, .2 if i < 2 else .01, dtype="float32")
                samples[::2] *= -1
                yield AudioChunk(samples, RATE, .75 * i)
            source.complete = True

        recovery = Recovery.__new__(Recovery)
        recovery.detector = object()
        recovery.adapter = Background()
        with TemporaryDirectory() as tmp, patch.object(bench._PacedWav, "stream", stream), (
                patch.object(SileroSpeechDetector, "detect", side_effect=[
                    [SpeechSpan(0, 12000)], [SpeechSpan(0, 12000)], []] * 2)), (
                patch.dict(sys.modules, {"silero_vad": unittest.mock.Mock(
                    get_speech_timestamps=lambda *a, **k: [{"start": 0, "end": 24000}])})):
            wav = Path(tmp) / "sample.wav"
            sf.write(wav, np.zeros(36000), RATE)
            report = recovery.compare(wav, Live(), "en", "hello world", 36000)
        for key in ("same_windows", "same_formals", "same_admission"):
            self.assertTrue(report[key])
        self.assertEqual(report["baseline"]["deletions"], 1)
        self.assertEqual(report["live"]["deletions"], 1)
        self.assertEqual(report["live"]["applied"], 1)
        self.assertEqual(recovery.adapter.length, 36000)
        self.assertEqual(report["edited"]["errors"], 0)
        self.assertEqual(report["edited"]["gained"], 1)
        self.assertEqual(report["live"]["common_delta_s"], report["edited"]["common_delta_s"])
