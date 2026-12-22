import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from score_secondary import compare, filter_secondary, score_ami


def event(text, received, confidence=0.8, start=0):
    return dict(text=text, received=received, confidence=confidence,
                start_time=start, end_time=start + 1)


def test_only_earlier_overlapping_whole_phrase_blocks_reply():
    primary = [event("Yes, I agree.", 3)]
    replies = [event("i agree", t) for t in (2, 3, 4)]
    replies.extend([event("yes", 5, start=1), event("yes please", 6)])
    assert filter_secondary(primary, replies) == replies[:2] + replies[3:]


def test_midpoint_rejection_keeps_the_word_on_its_original_stream():
    words = [score_ami.TimedWord(0, "remote", "yes", 0.5)]
    row = dict(start=0, speakers=["mic", "remote"],
               traces=[[event("yes", 3)], [event("yes", 2, 0.5)]],
               stats=dict(trigger=[0], words=1, edits=1, deletions=0, insertions=1, cpu_s=4))
    results, kept, offered = compare(dict(block=row, context=row), words)
    assert (kept, offered) == (0, 1)
    assert results["context"] == results["block"]
    assert results["context"][1] == {(0, 0): 1.5}
    assert results["accepted"] == (dict(words=1, edits=2, deletions=1, insertions=1), {}, 4)
