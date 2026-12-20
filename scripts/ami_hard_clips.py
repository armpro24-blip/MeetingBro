"""Reconstruct the difficult subset from a prior ES2002b replay (not needed to run)."""
import argparse
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parent))
import asr_metrics

SECONDS = 15
HELD_OUT = (1200, 1800)


def annotations(archive):
    """Match score_ami's stable speaker order for simultaneous word starts."""
    words = []
    with zipfile.ZipFile(archive) as z:
        for name in sorted(z.namelist()):
            if name.startswith("words/ES2002b.") and name.endswith(".words.xml"):
                with z.open(name) as stream:
                    words.extend((float(w.attrib["starttime"]), w.text)
                                 for w in ET.parse(stream).iter("w")
                                 if w.get("punc") != "true" and w.text)
    return sorted(words, key=lambda pair: pair[0])


def window(words, start):
    """Assign text by onset, excluding the right endpoint."""
    return asr_metrics._words(" ".join(t for s, t in words if start <= s < start + SECONDS))


def hardest(words, segments):
    """Rank dense development clips only; segment onset approximates old word timing."""
    old = sorted(((s["start_time"], s["text"]) for s in segments if s["start_time"] < 900),
                 key=lambda pair: pair[0])
    scores = []
    for start in range(0, 900, SECONDS):
        ref = window(words, start)
        if len(ref) >= 40:
            errors = asr_metrics.edit_distance(ref, window(old, start))
            scores.append((start, len(ref), errors, errors / len(ref)))
    return sorted(scores, key=lambda row: -row[-1])[:2]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive")
    parser.add_argument("segments", type=Path)
    args = parser.parse_args()
    print(hardest(annotations(args.archive), json.loads(args.segments.read_text(encoding="utf-8"))))
