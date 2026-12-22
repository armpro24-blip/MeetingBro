import asyncio
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import benchmark_paced_inputs as paced
from benchmark_paced_inputs import BLOCK, diagnostics, evaluate, mix, routes
from meetingbro.audio.vad import SpeechSpan
from score_ami import TimedWord


def test_mix_pairs_microphone_and_remote_blocks():
    mic = np.zeros(2 * BLOCK, dtype=np.float32)
    remote = mic.copy()
    mic[:BLOCK] = 0.1
    remote[BLOCK:] = 0.2
    mixed = asyncio.run(mix(mic, remote))
    np.testing.assert_allclose(mixed, (1.2 * mic + remote) / 2.2)


def test_leaked_word_does_not_replace_missing_source_word():
    words = [TimedWord(10, "mic", "yes", 11), TimedWord(10.5, "remote", "no", 12)]
    wrong = (["yes", "no"], [3, 3], [], {})
    counts, separate = evaluate(words, 10, {"mic": wrong, "remote": ([], [], [], {})})
    assert counts == dict(words=2, edits=2, deletions=1, insertions=1)
    assert separate == {(0, 0): 2}
    counts, mixed = evaluate(words, 10, {None: wrong})
    assert counts["edits"] == 0
    assert mixed == {(0, 0): 2, (1, 0): 1}


def test_gate_shares_only_the_arrived_pair_and_rejoins_mix(monkeypatch):
    seen = []

    def spans(self, x, rate):
        assert len(x) == BLOCK
        seen.append(x[0])
        return [SpeechSpan(0, BLOCK)] if x[0] else []

    monkeypatch.setattr(paced.bench.SileroSpeechDetector, "detect", spans)
    mic = np.repeat([0., .5, .01], BLOCK)
    remote = np.ones_like(mic)
    mixed = (mic + remote) / 2
    flags = []
    primary, secondary = routes(mic, remote, mixed, flags)
    assert not seen
    for k, dual in enumerate([False, True, False]):
        i = k * BLOCK
        np.testing.assert_array_equal(secondary(i), 1 if dual else 0)
        np.testing.assert_array_equal(primary(i), (mic if dual else mixed)[i:i+BLOCK])
        assert seen == [v for j in range(k + 1) for v in (mic[j*BLOCK], 1)]
    assert flags == [False, True, False]


def test_context_uses_past_audio_but_only_routes_current_overlap(monkeypatch):
    seen = []

    def spans(self, x, rate):
        seen.append((self._threshold, list(x[::BLOCK])))
        return [SpeechSpan(0, BLOCK)]

    monkeypatch.setattr(paced.bench.SileroSpeechDetector, "detect", spans)
    audio = np.repeat([.1, .2, .3], BLOCK)
    flags = []
    primary, secondary = routes(audio, audio, audio, flags, "context")
    for i in range(0, len(audio), BLOCK):
        primary(i)
        secondary(i)
    assert flags == [True, False, False]
    assert seen == [(0.30, pair) for pair in ([.1], [.1, .2], [.2, .3]) for _ in range(2)]


def test_boundary_word_is_scored_once_by_midpoint():
    words = [TimedWord(10, "mic", "yes", 10.5), TimedWord(10.5, "remote", "no", 11),
             TimedWord(10.8, "mic", "why", 11)]
    flags = [False, True]
    assert diagnostics(words, 10, flags) == dict(trigger=[1], truth=[1], switches=1, split=[1])
    both = {"mic": (["yes", "no", "why"], [2]*3, [], {}),
            "remote": (["no"], [2], [], {})}
    counts, matches = evaluate(words, 10, both, flags)
    assert counts == dict(words=3, edits=1, deletions=0, insertions=1)
    assert len(matches) == 3
