from pathlib import Path
import sys
import weakref
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from benchmark_decoder_fusion import instrument_encoders, native_adapter, native_words
from meetingbro.asr.faster_whisper_adapter import FasterWhisperAdapter


def test_native_words_follow_formal_retry_and_leave_shared_model_unchanged():
    calls = []

    def transcribe(samples, **options):
        calls.append(options["word_timestamps"])
        confidence = 0.9 if options["beam_size"] == 5 else 0.2
        word = SimpleNamespace(word=" Hi", probability=confidence, start=0.25, end=0.75)
        segment = SimpleNamespace(text=" Hi", start=0.25, end=0.75, words=[word])
        return iter([segment]), SimpleNamespace(language="en")

    base = FasterWhisperAdapter()
    base._model = SimpleNamespace(encode=None, transcribe=transcribe)
    decoded = []
    adapter = native_adapter(base, decoded)
    samples = np.zeros(16000, dtype=np.float32)
    adapter.transcribe(samples, 16000)
    window = adapter.for_window()
    window.transcribe(samples, 16000)
    seg, = window.transcribe(samples, 16000, quality_preset="retry")
    base.transcribe(samples, 16000)
    assert calls == [False, True, True, False]
    event = dict(start_time=5.25, text="Hi", confidence=seg.confidence)
    assert native_words(decoded, event) == [
        dict(text=" Hi", probability=0.9, start=5.25, end=5.75)]
    with pytest.raises(ValueError):
        native_words(decoded * 2, event)
    with pytest.raises(ValueError):
        native_words(decoded, dict(event, text="Hi again"))


def test_exact_reuse_tracks_retry_and_releases_old_output():
    base = FasterWhisperAdapter()
    base._model = SimpleNamespace(encode=np.copy)
    aligner = SimpleNamespace(encode=np.negative)
    adapter, alignment, counts = instrument_encoders(base, aligner, "reuse")
    features = np.ones((2, 4), dtype=np.float32)
    window = adapter.for_window()
    first = window._model.encode(features)
    assert window._model.encode(features) is first  # formal retry cache
    assert alignment.encode(features.copy()) is first
    for mismatch in (features.T, features.view(np.int32), features + 1):
        np.testing.assert_array_equal(alignment.encode(mismatch), -mismatch)

    retry = window._model.encode(features + 2)
    assert alignment.encode(features + 2) is retry
    np.testing.assert_array_equal(alignment.encode(features), -features)
    assert counts == dict(decode_encodes=2, alignment_encodes=4, hits=2)
    assert base._model.encode is np.copy and aligner.encode is np.negative

    old, last = weakref.ref(first), weakref.ref(retry)
    del window, first, retry
    assert old() is None
    del adapter, alignment
    assert last() is None


def test_lazy_always_pays_for_requested_alignment():
    base = FasterWhisperAdapter()
    base._model = SimpleNamespace(encode=np.copy)
    adapter, alignment, counts = instrument_encoders(base, base._model, "lazy")
    features = np.ones(2)
    assert adapter._model.encode(features) is not alignment.encode(features)
    assert counts == dict(decode_encodes=1, alignment_encodes=1, hits=0)
