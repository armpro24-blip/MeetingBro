import sys
from pathlib import Path
import zipfile

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from score_ami import TimedWord, overlap_alignment, overlap_diagnostics, score, timed_reference


@pytest.mark.parametrize("hypothesis, matches, deleted, inserted, replaced", [
    (["extra", "one", "two", "three", "alone"], 3, 0, 1, 0),
    (["one", "wrong", "three", "alone"], 2, 0, 0, 1),
    (["one", "three", "alone"], 2, 1, 0, 0),
    (["alone"], 0, 3, 0, 0),
])
def test_exact_overlap_matches(hypothesis, matches, deleted, inserted, replaced):
    words = [TimedWord(0, "A", "One-two", 2), TimedWord(1, "B", "three", 3),
             TimedWord(3, "B", "alone", 4)]
    assert overlap_alignment(words, hypothesis) == dict(
        words=4, overlap_words=3, nonoverlap_words=1, overlap_matches=matches,
        overlap_deletions=deleted, nonoverlap_deletions=0, deletions=deleted,
        insertions=inserted, substitutions=replaced, edits=deleted + inserted + replaced)


def test_timing_indices_skip_edits_and_expand_words():
    words = [TimedWord(0, "A", "One-two", 2), TimedWord(2, "B", "three", 3)]
    indices = {}
    overlap_alignment(words, ["extra", "one", "wrong", "three"], matches=indices)
    assert indices == {0: 1, 2: 3}


def test_interleaved_speakers_and_word_edits(tmp_path):
    archive = tmp_path / "references.zip"
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr("words/demo.B.words.xml", '<r><w starttime="2" endtime="unknown">Two</w></r>')
        z.writestr("words/demo.A.words.xml", '<r><w starttime="1">One</w>'
                   '<w punc="true">.</w><w starttime="3">three</w></r>')
        z.writestr("words/other.A.words.xml", '<r><w starttime="1">Other</w></r>')
    segments = [{"start_time": 3, "text": "four"}, {"start_time": 1, "text": "ONE, two"}]
    assert score(archive, "demo", segments) == dict(
        speakers=2, reference_words=3, hypothesis_words=3, edits=1, wer=1 / 3)
    assert score(archive, "demo", [])["wer"] == 1
    with pytest.raises(ValueError, match="No reference"):
        score(archive, "missing", [])
    with pytest.raises(ValueError, match="endtime"):
        score(archive, "demo", segments, diagnostics=True)


def test_tied_onsets_and_normalized_overlap_tokens(tmp_path):
    archive = tmp_path / "references.zip"
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr("words/demo.B.words.xml", '<r><w starttime="1" endtime="2">last</w></r>')
        z.writestr("words/demo.A.words.xml", '<r><w starttime="1" endtime="3">One-two</w>'
                   '<w punc="true">.</w><w starttime="1" endtime="2">next</w>'
                   '<w starttime="2" endtime="4">alone</w></r>')
    _, words = timed_reference(archive, "demo")
    assert [w.text for w in words] == ["One-two", "next", "last", "alone"]
    segments = [{"start_time": 1, "text": "NEXT last!"}]
    assert score(archive, "demo", segments, diagnostics=True) == dict(
        speakers=2, reference_words=5, hypothesis_words=2, edits=3, wer=3 / 5,
        overlap_words=4, nonoverlap_words=1, overlap_deletions=2, nonoverlap_deletions=1)


def test_zero_duration_and_touching_words_do_not_overlap():
    words = [TimedWord(0, "A", "one", 2), TimedWord(1, "B", "two", 1),
             TimedWord(2, "B", "three", 3)]
    assert overlap_diagnostics(words, []) == dict(
        edits=3, overlap_words=0, nonoverlap_words=3, overlap_deletions=0,
        nonoverlap_deletions=3)


@pytest.mark.parametrize("hypothesis, edits, overlap_deleted", [
    (["b", "b"], 2, 0),  # Diagonal substitution beats deleting the final a on a tie.
    (["b", "a", "b"], 2, 1),  # Delete final a rather than insert final b.
])
def test_backtrack_ties(hypothesis, edits, overlap_deleted):
    words = [TimedWord(0, "A", "a", 1), TimedWord(1, "A", "b", 3),
             TimedWord(2, "B", "a", 4)]
    assert overlap_diagnostics(words, hypothesis) == dict(
        edits=edits, overlap_words=2, nonoverlap_words=1,
        overlap_deletions=overlap_deleted, nonoverlap_deletions=1 - overlap_deleted)
