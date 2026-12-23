import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from score_secondary import compare, filter_secondary, fuse_words, score_ami, unambiguous_text


def event(text, received, confidence=0.8, start=0):
    return dict(text=text, received=received, confidence=confidence,
                start_time=start, end_time=start + 1)


def test_only_earlier_overlapping_whole_phrase_blocks_reply():
    primary = [event("Yes, I agree.", 3)]
    replies = [event("i agree", t) for t in (2, 3, 4)]
    replies.extend([event("yes", 5, start=1), event("yes please", 6)])
    assert filter_secondary(primary, replies) == replies[:2] + replies[3:]


def word(text, start, probability):
    return dict(text=text, start=start, end=start + 0.2, probability=probability)


def test_word_rescue_requires_confidence_and_duration():
    words = [word("yes", 0, 0.8), word("right", 0.2, 0.81), word("now", 0.4, 0.9)]
    words[-1]["end"] = 0.4
    assert fuse_words([], event("yes right now", 2, 0.4), words) == "right"


def test_only_weak_overlapping_pair_removed_without_lookahead():
    reply = event("we can stay", 3)
    words = [word("we", 0, 0.1), word("can", 0.2, 0.2), word("stay", 0.4, 0.9)]
    for t in (3, 4):
        assert fuse_words([event("We can stay.", t)], reply, words) == reply["text"]
    assert fuse_words([event("we can", 2, start=0.2)], reply, words) == reply["text"]
    assert fuse_words([event("We can stay.", 2)], reply, words) == "stay"


def test_preserve_shared_word_and_repeated_reply():
    for text, earlier in [("for us", "for lunch"), ("no no no", "no no")]:
        words = [word(w, i * 0.2, 0.1) for i, w in enumerate(text.split())]
        assert fuse_words([event(earlier, 1)], event(text, 2), words) == text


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


def test_conditional_alignment_matches_fusion_and_defers_possible_copies():
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers

    pieces = ["Ġyes", ",", "Ġplease", ".", "<|endoftext|>", "<|notimestamps|>"]
    tokenizer = Tokenizer(models.WordLevel({w: i for i, w in enumerate(pieces)}))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel()
    tokenizer.decoder = decoders.ByteLevel()
    model = SimpleNamespace(hf_tokenizer=tokenizer, model=SimpleNamespace(is_multilingual=False))
    reply = event("yes, please.", 2)
    words = [word(" yes", 0, 0), word(" please", 0.2, 0)]
    history = [event("yes", 1), event("yes please", 2)]
    assert unambiguous_text(model, history, reply) == fuse_words(history, reply, words) == "yes please"
    assert unambiguous_text(model, [event("YES PLEASE", 1)], reply) is None
    assert unambiguous_text(model, [], dict(reply, confidence=0.5)) is None
