from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from benchmark_decoder_fusion import native_adapter, native_words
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
