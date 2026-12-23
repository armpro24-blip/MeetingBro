"""Compare PR60 recovery, context and causal acceptance on cached paced events."""
import argparse
from collections import Counter
import json
from pathlib import Path
import time

import numpy as np

from benchmark_paced_inputs import BLOCK, CHUNK, RATE, SECONDS, _words, bench, evaluate, read, score_ami


def _tokenize(model, event):
    from faster_whisper.tokenizer import Tokenizer

    tokenizer = Tokenizer(model.hf_tokenizer, model.model.is_multilingual,
                          task="transcribe", language="en")
    tokens = tokenizer.encode(" " + event["text"].strip())
    return tokenizer, tokens


def unambiguous_text(model, history, event):
    """Return the exact fused text if alignment cannot affect acceptance."""
    if event["confidence"] <= 0.5:
        return None
    tokenizer, tokens = _tokenize(model, event)
    # Match find_alignment splitting, including punctuation and contractions.
    pieces, _ = tokenizer.split_to_word_tokens(tokens + [tokenizer.eot])
    words = [w.strip() for w in pieces[:-1] if _words(w)]
    text = " ".join(words)
    keys = _words(text)
    if keys != _words(event["text"]):
        raise ValueError("Tokenization changed normalized text")
    # Any copied word pair must share at least one normalized bigram.
    pairs = set(zip(keys, keys[1:]))
    for p in history:
        if p["received"] < event["received"]:
            phrase = _words(p["text"])
            if not pairs.isdisjoint(zip(phrase, phrase[1:])):
                return None
    return text


def align(model, audio, event):
    """Force-align only the delivered hypothesis to its routed audio."""
    from faster_whisper.transcribe import pad_or_trim

    start = event["start_time"]
    end = min(event["end_time"], event["received"])
    samples = audio[round(start * RATE):round(end * RATE)]
    if start < 0 or end <= start or samples.size < RATE // 50:
        raise ValueError("Missing audio for word alignment")
    tokenizer, tokens = _tokenize(model, event)
    encoded = model.encode(pad_or_trim(model.feature_extractor(samples)))
    aligned, = model.find_alignment(tokenizer, [tokens], encoded, [samples.size // 160])
    words = [dict(text=w["word"], start=start + w["start"], end=start + w["end"],
                  probability=float(w["probability"])) for w in aligned if _words(w["word"])]
    if [t for w in words for t in _words(w["text"])] != _words(event["text"]):
        raise ValueError("Alignment changed normalized text")
    return words


def fuse_words(primary, event, words):
    """Rescue confident words and suppress weak copies of earlier phrases."""
    keys = [_words(w["text"]) for w in words]
    copies = set()
    for p in primary:
        if p["received"] >= event["received"]:
            continue
        phrase = _words(p["text"])
        for i in range(1, len(words)):
            # A single shared word or repeated reply is ambiguous across speakers.
            if keys[i-1] == keys[i]:
                continue
            pair = keys[i-1] + keys[i]
            if (all(max(w["start"], p["start_time"]) < min(w["end"], p["end_time"])
                    for w in words[i-1:i+1])
                    and any(phrase[j:j+len(pair)] == pair for j in range(len(phrase)))):
                copies.update((i-1, i))
    return " ".join(w["text"].strip() for i, w in enumerate(words)
                    if (w["probability"] > 0.8 and w["end"] > w["start"])
                    or (event["confidence"] > 0.5 and i not in copies))


def fuse(primary, secondary, model, remote, flags):
    """Simulate a serial alignment worker on cached formal arrivals."""
    ready = cpu = 0.0
    fused = []
    for event in secondary:
        then, before = time.perf_counter(), time.process_time()
        # Reconstruct only blocks already complete by this arrival.
        n = min(len(flags), int(event["received"] // CHUNK))
        audio = remote[:n*BLOCK].copy()
        audio.reshape(n, BLOCK)[np.logical_not(flags[:n])] = 0
        words = align(model, audio, event)
        text = fuse_words(primary, event, words)
        cpu += time.process_time() - before
        ready = max(ready, event["received"]) + (time.perf_counter() - then)
        print(json.dumps(dict(aligned_words=len(words), kept_tokens=len(_words(text)),
                              extra_lag_s=ready - event["received"])))
        fused.append(dict(event, text=text, received=ready))
    return fused, cpu


def accept_secondary(event, previous_primary):
    """Keep above-midpoint results unless an overlapping primary already said the phrase."""
    if event["confidence"] <= 0.5:
        return False
    phrase = _words(event["text"])
    for primary in previous_primary:
        if max(event["start_time"], primary["start_time"]) >= min(event["end_time"], primary["end_time"]):
            continue
        words = _words(primary["text"])
        if any(words[i:i+len(phrase)] == phrase for i in range(len(words) - len(phrase) + 1)):
            return False
    return True


def filter_secondary(primary, secondary):
    """Simulate formal arrivals. Tied timestamps give no evidence of prior delivery."""
    history, accepted = [], []
    for event in secondary:
        while len(history) < len(primary) and primary[len(history)]["received"] < event["received"]:
            history.append(primary[len(history)])
        if accept_secondary(event, history):
            accepted.append(event)
    return accepted


def tokens(events):
    hyp, times = [], []
    for event in sorted(events, key=lambda e: e["start_time"]):
        words = _words(event["text"])
        hyp.extend(words)
        times.extend([event["received"]] * len(words))
    return hyp, times, [], {}


def compare(pair, reference, model=None, remote=None):
    """Score one clip, preserving routing ownership even for rejected speech."""
    results = {}
    for gate in ("block", "context"):
        row = pair[gate]
        start, stats = row["start"], row["stats"]
        words = [w for w in reference if w.start < start + SECONDS and w.end > start]
        flags = [i in stats["trigger"] for i in range(round(SECONDS / CHUNK))]
        primary, secondary = row["traces"]
        speakers = row["speakers"]
        runs = dict(zip(speakers, (tokens(primary), tokens(secondary))))
        counts, delays = evaluate(words, start, runs, flags)
        if any(stats[k] != v for k, v in counts.items()):
            raise ValueError("Cache does not reproduce original paced scores")
        results[gate] = counts, delays, stats["cpu_s"]
        if gate == "context":
            kept = filter_secondary(primary, secondary)
            runs[speakers[1]] = tokens(kept)
            results["accepted"] = (*evaluate(words, start, runs, flags), stats["cpu_s"])
            if model is not None:
                fused, cpu = fuse(primary, secondary, model, remote, flags)
                runs[speakers[1]] = tokens(fused)
                results["fusion"] = (*evaluate(words, start, runs, flags), stats["cpu_s"] + cpu)
    return results, len(kept), len(secondary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--fusion", nargs=2, type=Path, metavar=("HEADSETS", "SMALL"))
    args = parser.parse_args()
    clips = {}
    for line in args.cache.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        pair = clips.setdefault(row["start"], {})
        if row["gate"] in pair:
            raise ValueError("Duplicate cached run")
        pair[row["gate"]] = row
    meeting, = {Path(r["speakers"][0]).name.split(".")[0] for p in clips.values() for r in p.values()}
    _, reference = score_ami.timed_reference(args.archive, meeting)
    totals = {mode: Counter() for mode in ("block", "context", "accepted")}
    model = None
    if args.fusion:
        directory, small = args.fusion
        model = bench._warm_model(small)._model
        totals["fusion"] = Counter()
    lag = {mode: [] for mode in totals}
    for start, pair in clips.items():
        remote = None
        if model is not None:
            speaker = Path(pair["context"]["speakers"][1]).name.split(".")[1]
            remote = read(directory, ord(speaker) - ord("A"), start, meeting)
        results, kept, offered = compare(pair, reference, model, remote)
        common = set.intersection(*(set(d) for _, d, _ in results.values()))
        for mode, (counts, delays, cpu) in results.items():
            totals[mode].update(counts)
            totals[mode]["replay_cpu_s"] += cpu
            lag[mode].extend(delays[key] for key in common)
        print(json.dumps(dict(start=start, kept=kept, offered=offered,
                              scores={mode: result[0] for mode, result in results.items()})))
    for mode, counts in totals.items():
        samples = lag[mode]
        print(json.dumps(dict(mode=mode, **counts, wer=counts["edits"]/counts["words"],
                              substitutions=counts["edits"]-counts["deletions"]-counts["insertions"],
                              matched=len(samples),
                              p50_p95_s=np.percentile(samples, [50, 95]).tolist() if samples else None)))


if __name__ == "__main__":
    main()
