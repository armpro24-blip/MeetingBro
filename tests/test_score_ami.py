import sys
from pathlib import Path
import zipfile

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from score_ami import score


def test_interleaved_speakers_and_word_edits(tmp_path):
    archive = tmp_path / "references.zip"
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr("words/demo.B.words.xml", '<r><w starttime="2">Two</w></r>')
        z.writestr("words/demo.A.words.xml", '<r><w starttime="1">One</w>'
                   '<w punc="true">.</w><w starttime="3">three</w></r>')
        z.writestr("words/other.A.words.xml", '<r><w starttime="1">Other</w></r>')
    segments = [{"start_time": 3, "text": "four"}, {"start_time": 1, "text": "ONE, two"}]
    assert score(archive, "demo", segments) == dict(
        speakers=2, reference_words=3, hypothesis_words=3, edits=1, wer=1 / 3)
    assert score(archive, "demo", [])["wer"] == 1
    with pytest.raises(ValueError, match="No reference"):
        score(archive, "missing", [])
