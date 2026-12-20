import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import benchmark_long_meeting as bench
from meetingbro.asr.base import ASRSegment
from meetingbro.audio.vad import SpeechSpan


def test_realtime_private_replay(monkeypatch, capsys):
    class SyntheticASR:
        def transcribe(self, samples, sample_rate, **kwargs):
            assert kwargs["forced_language"] == "en"
            return [ASRSegment(0, 0.4, "private synthetic sentence", "en", 0.99)]

    monkeypatch.setattr(bench, "_warm_model", lambda _: SyntheticASR())
    monkeypatch.setattr(bench.SileroSpeechDetector, "detect",
                        lambda self, samples, rate: [SpeechSpan(0, len(samples))])
    with tempfile.TemporaryDirectory() as tmp:
        wav = Path(tmp) / "sensitive_name.wav"
        out = Path(tmp) / "results"
        sf.write(wav, 0.1 * np.sin(np.arange(16000) * 0.1), 16000)
        monkeypatch.setattr(sys, "argv", ["bench", str(wav), "--model-dir", tmp, "--output-dir", str(out)])
        bench.main()
        summary = (out / "summary.json").read_text(encoding="utf-8")
        segments = json.loads((out / "segments.json").read_text(encoding="utf-8"))
    stats = json.loads(summary)
    assert json.loads(capsys.readouterr().out) == stats
    assert "private" not in summary and "sensitive_name" not in summary
    assert segments == [dict(start_time=0, end_time=0.4, text="private synthetic sentence")]
    assert stats["formal_events"] == stats["segments"] == 1
    assert stats["chunks"] == 2 and stats["duration_s"] == 1
    assert 1 <= stats["wall_s"]
    assert 0.59 <= stats["formal_emit_lag_s"]["p50"] <= stats["wall_s"] - 0.4
    assert stats["peak_rss_bytes"] > 0 and stats["cpu_s"] >= 0
    assert stats["input_queue_drops"] == stats["source_drops"] == stats["event_drops"] == 0
    assert not stats["errors_by_code"]


def test_reject_stereo(tmp_path):
    wav = tmp_path / "stereo.wav"
    sf.write(wav, np.zeros((100, 2)), 16000)
    with pytest.raises(ValueError, match="mono"):
        bench._PacedWav(wav)
