"""Score one AMI headset mix against time-ordered words from the manual ZIP."""
import argparse
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parent))
import asr_metrics


def score(archive, meeting, segments):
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
                        words.append((float(word.attrib["starttime"]), word.text))

    # Stable ties follow speaker filename, then annotation order within that speaker.
    words.sort(key=lambda pair: pair[0])
    reference = asr_metrics._words(" ".join(text for _, text in words))
    if not reference:
        raise ValueError("No reference words for this meeting")
    hypothesis = asr_metrics._words(" ".join(
        segment["text"] for segment in sorted(segments, key=lambda s: s["start_time"])
    ))
    edits = asr_metrics.edit_distance(reference, hypothesis)
    return dict(speakers=speakers, reference_words=len(reference),
                hypothesis_words=len(hypothesis), edits=edits, wer=edits / len(reference))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="Official AMI manual annotations ZIP")
    parser.add_argument("meeting")
    parser.add_argument("segments", type=Path, help="Private benchmark_long_meeting output")
    args = parser.parse_args()
    print(json.dumps(score(args.archive, args.meeting, json.loads(args.segments.read_text(encoding="utf-8")))))
