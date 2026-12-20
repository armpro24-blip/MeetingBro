# Avoiding a second decode of buffered speech

In a paced replay of [one 38-minute AMI meeting](long-meeting.md), the word error rate fell from **46.3% to 32.9%**. The change reduced repeated text and CPU work. It also left more reference words unmatched as deletions and increased formal caption delays.

The voice activity detector can return an empty list while it holds speech for the next chunk. The weak-speech fallback treated that as a missed utterance. Both paths could then transcribe the same audio. The fallback now waits while the detector holds speech. It still handles missed speech, and it does not delete repeated phrases by matching text.

## Full meeting

Same source, scoring, four-thread Whisper small and paced shared-preview harness as the [previous run](long-meeting.md). The desktop disables shared preview by default. These are single backend runs, not desktop latency guarantees.

| Metric | Before | After |
|---|---:|---:|
| Word edits / 7,365 reference words | 3,411 | 2,423 |
| Insertions / substitutions / deletions | 1,072 / 1,262 / 1,077 | 181 / 660 / 1,582 |
| Exact matches | 5,026 | 5,123 |
| Adjacent overlapping segments repeating at least four boundary words | 42 | 0 |
| CPU seconds | 3,229.53 | 2,349.16 |
| Peak working set (MiB) | 893.3 | 892.4 |
| Formal lag, median / p95 / max (s) | 3.86 / 7.50 / 41.78 | 4.98 / 8.28 / 49.44 |
| Formal segments | 910 | 728 |
| Input queue drops | 0 | 0 |

A second Levenshtein calculation confirmed both edit totals. Backtracking prefers the diagonal, then deletion, then insertion on ties. Different optimal alignments can change the breakdown. The reference merges four speakers by word onset. A deletion can reflect speech overlap or alignment, even when the audio queue drops nothing. The repetition check counts an exact normalized suffix and prefix with intersecting timestamps; it is a diagnostic, not a rule for discarding speech. The updated run reported two recognition safeguards and one silence warning.

## Hard clips and controls

We ranked dense 15-second blocks in the first 900 seconds by the old replay's word error rate. Whole hypothesis segments were assigned by onset, so ranking is approximate. The top two blocks began at 495 and 465 seconds (126 reference words). We fixed two unranked blocks at 1,200 and 1,800 seconds (106 words) before comparing modes. They come from the same meeting. A separate 45-second diagnostic at 438 seconds overlaps one hard block and is excluded from these totals.

| Final transcript errors | Hard before / after | Unranked before / after |
|---|---:|---:|
| Paced desktop setting, Whisper with preview off | 85 / 54 | 71 / 45 |
| Paced enhanced setting, Qwen3 preview and Whisper final | 89 / 54 | 71 / 46 |
| Unpaced, preview off, 4 s segment cap | 85 / 54 | 71 / 45 |
| Unpaced, preview off, 8 s segment cap | 91 / 49 | 47 / 34 |

The revised desktop setting used 64.8 CPU seconds across those four clips. Enhanced preview used 182.0 seconds for similar final text accuracy. This comparison does not measure the value of seeing partial captions sooner. The 8 s cap helped after the fix in unpaced tests. It remains experimental because those tests bypass real-time arrival and cannot measure the resulting wait.

## Same audio window, different adapters

We sent the same 15 seconds of audio to each adapter in one call. We also froze eight further starts (930, 1050, 1140, 1320, 1440, 1560, 1680 and 1980 seconds) before scoring them. These runs bypass session logic. Each block contributes its own edit distance; WER uses the pooled reference count.

| Adapter | Hard edits | Unranked edits | Extra edits | Total / 685 | CPU seconds |
|---|---:|---:|---:|---:|---:|
| Whisper small int8 | 47 | 35 | 171 | 253 (36.9%) | 63.64 |
| Qwen3-ASR 0.6B int8 | 58 | 36 | 177 | 271 (39.6%) | 80.19 |

Whisper had 62 edits on the 49-word block at 1,980 seconds versus 10 for Qwen3. We retained that outlier. The pooled result supports keeping Whisper as the default in this setup. Whisper used four CPU threads and internal voice detection. Qwen3 used two threads with sherpa-onnx 2.0.4 and token limits 256/96. English was fixed for Whisper and used for script filtering by Qwen3. CPU times exclude model loading. These settings compare the adapters as configured, not the underlying models in isolation.

## Reproduce

Follow the [long replay instructions](long-meeting.md) with the AMI ES2002b headset mix and manual annotations. Use the same Windows backend environment plus the [Qwen3 model](https://huggingface.co/csukuangfj2/sherpa-onnx-qwen3-asr-0.6B-int8-2026-03-25). Keep the original segments in a private temporary directory. For the before comparison use the same new scripts with the backend at commit `65d41e2` in a separate checkout.

```powershell
python -IB scripts/ami_hard_clips.py $manualZip $oldSegments
python -IB scripts/benchmark_hard_clips.py $wav $manualZip $small $qwen
python -IB scripts/benchmark_hard_clips.py $wav $manualZip $small $qwen --split extra
```

The selection script uses the old transcript for ranking only. The runner uses fixed times and prints aggregate counts per clip. The manual text and model outputs stay local.
