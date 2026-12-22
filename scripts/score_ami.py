"""Score one AMI headset mix against time-ordered words from the manual ZIP."""
import argparse
import json
from pathlib import Path
import sys
from typing import NamedTuple
import xml.etree.ElementTree as ET
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parent))
import asr_metrics


class TimedWord(NamedTuple):
    """AMI word before normalization; end is optional for ordinary WER only."""
    start: float
    speaker: str
    text: str
    end: float | None = None


def timed_reference(archive, meeting) -> tuple[int, list[TimedWord]]:
    """Read speaker count and onset-ordered, non-punctuation AMI words."""
    words = []
    speakers = 0
    with zipfile.ZipFile(archive) as annotations:
        for name in sorted(annotations.namelist()):
            if not (name.startswith(f"words/{meeting}.") and name.endswith(".words.xml")):
                continue
            speakers += 1
            with annotations.open(name) as stream:
                for word in ET.parse(stream).iter("w"):
                    if word.get("punc") != "true" and word.text:
                        try:
                            end = float(word.get("endtime", ""))
                        except ValueError:
                            end = None  # Ordinary WER needs only the onset.
                        words.append(TimedWord(float(word.attrib["starttime"]), name,
                                               word.text, end))

    # Stable ties follow speaker filename, then annotation order within that speaker.
    words.sort(key=lambda word: word.start)
    return speakers, words


def overlap_alignment(words: list[TimedWord], hypothesis: list[str], *, matches=None) -> dict[str, int]:
    """Count errors and optionally map matching reference token indices to hypothesis indices."""
    words = sorted(words, key=lambda w: (w.start, w.speaker))
    active = []
    overlaps = set()
    for i, word in enumerate(words):
        if word.end is None:
            raise ValueError("Overlap diagnostics require endtime for every word")
        if word.end <= word.start:
            continue
        active = [k for k in active if words[k].end > word.start]
        for k in active:
            if words[k].speaker != word.speaker:
                overlaps.update((k, i))
        active.append(i)

    reference = [(token, k in overlaps) for k, word in enumerate(words)
                 for token in asr_metrics._words(word.text)]
    # One cost row and one byte per cell (~42 MiB for ES2002b).
    deletion, insertion = 1, 2  # Zero-filled rows default to diagonal.
    n = len(hypothesis)
    costs = list(range(n + 1))
    trace = []
    for i, (token, _) in enumerate(reference, 1):
        row = bytearray(n + 1)
        trace.append(row)
        prev, costs[0] = costs[0], i
        for j, other in enumerate(hypothesis, 1):
            diag = prev + (token != other)
            prev = costs[j]
            delete, insert = prev + 1, costs[j - 1] + 1
            if diag <= delete and diag <= insert:
                costs[j] = diag
            elif delete <= insert:
                costs[j] = delete
                row[j] = deletion
            else:
                costs[j] = insert
                row[j] = insertion

    i, j = len(reference), n
    deletions = overlap_deletions = overlap_matches = 0
    while i:
        step = trace[i - 1][j] if j else deletion
        if step == deletion:
            deletions += 1
            overlap_deletions += reference[i - 1][1]
        elif step != insertion and reference[i - 1][0] == hypothesis[j - 1]:
            if matches is not None:
                matches[i - 1] = j - 1
            overlap_matches += reference[i - 1][1]
        if step != insertion:
            i -= 1
        if step != deletion:
            j -= 1
    overlap_words = sum(flag for _, flag in reference)
    insertions = n - len(reference) + deletions
    return dict(words=len(reference), edits=costs[n], overlap_words=overlap_words,
                overlap_matches=overlap_matches, insertions=insertions, deletions=deletions,
                substitutions=costs[n] - deletions - insertions,
                nonoverlap_words=len(reference) - overlap_words,
                overlap_deletions=overlap_deletions,
                nonoverlap_deletions=deletions - overlap_deletions)


def overlap_diagnostics(words: list[TimedWord], hypothesis: list[str]) -> dict[str, int]:
    """Return the original deletion-only diagnostic fields."""
    counts = overlap_alignment(words, hypothesis)
    return {key: counts[key] for key in ("edits", "overlap_words", "nonoverlap_words",
                                         "overlap_deletions", "nonoverlap_deletions")}


def score(archive, meeting, segments, *, diagnostics=False):
    """Score segments, optionally including deletion counts by reference overlap."""
    speakers, words = timed_reference(archive, meeting)
    reference = asr_metrics._words(" ".join(word.text for word in words))
    if not reference:
        raise ValueError("No reference words for this meeting")
    hypothesis = asr_metrics._words(" ".join(
        segment["text"] for segment in sorted(segments, key=lambda s: s["start_time"])
    ))
    metrics = (overlap_diagnostics(words, hypothesis) if diagnostics else
               dict(edits=asr_metrics.edit_distance(reference, hypothesis)))
    return dict(speakers=speakers, reference_words=len(reference),
                hypothesis_words=len(hypothesis), **metrics, wer=metrics["edits"] / len(reference))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="Official AMI manual annotations ZIP")
    parser.add_argument("meeting")
    parser.add_argument("segments", type=Path, help="Private benchmark_long_meeting output")
    parser.add_argument("--overlap-diagnostics", action="store_true",
                        help="Split reference tokens and deletions by cross-speaker overlap")
    args = parser.parse_args()
    segments = json.loads(args.segments.read_text(encoding="utf-8"))
    print(json.dumps(score(args.archive, args.meeting, segments, diagnostics=args.overlap_diagnostics)))
