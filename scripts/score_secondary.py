"""Compare PR60 recovery, context and causal acceptance on cached paced events."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from benchmark_paced_inputs import CHUNK, SECONDS, _words, evaluate, score_ami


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


def compare(pair, reference):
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
    return results, len(kept), len(secondary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("archive", type=Path)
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
    lag = {mode: [] for mode in totals}
    for start, pair in clips.items():
        results, kept, offered = compare(pair, reference)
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
