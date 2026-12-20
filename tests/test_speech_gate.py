import numpy as np

from meetingbro.audio.vad import SileroSpeechDetector


def test_silence_uses_the_bundled_model_not_the_energy_fallback():
    detector = SileroSpeechDetector(energy_rms_threshold=0)
    # With a zero threshold the fallback would accept every nonempty block.
    for rate in (16000, 8000):
        assert detector.detect(np.zeros(rate // 2, dtype=np.float32), rate) == []
