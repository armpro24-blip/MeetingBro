# Overlapping speech on one AMI meeting

An 8 s speech buffer recovered 19 more exact matches among 445 overlapping reference words than a 4 s buffer. It also doubled insertions across the clips. Keep the live settings unchanged: this comparison used offline playback, and the [continuous replay](two-stage.md) did not establish a latency benefit.

| Offline setting | Overlap matches | Overlap deletions | All insertions | All errors / 1,060 words | CPU seconds |
| --- | ---: | ---: | ---: | ---: | ---: |
| 4 s | 145 | 262 | 10 | 441 (41.60%) | 263.72 |
| 4 s with pre-emphasis | 160 | 256 | 11 | 421 (39.72%) | 258.16 |
| 8 s | 164 | 234 | 20 | 420 (39.62%) | 157.52 |

## Where the difference came from

| Group (four clips each) | Overlap words | Matches: 4 s / filtered / 8 s | Total errors: 4 s / filtered / 8 s |
| --- | ---: | ---: | ---: |
| Dense overlap | 136 | 40 / 46 / 43 | 141 / 139 / 140 |
| Held clips | 168 | 61 / 70 / 62 | 145 / 130 / 139 |
| No overlap | 0 | 0 / 0 / 0 | 37 / 34 / 36 |
| Additional overlap | 141 | 44 / 44 / 59 | 118 / 118 / 105 |

The longer buffer improved overlap matches in eight clips, tied in two and lost matches in two. The additional group, selected after the first filter comparison, contributed 15 of the 19 extra matches. On the clip starting at 645 s, total errors rose from 19 to 30 with filtering and to 25 with the longer buffer.

## Reproduce

Use the [AMI corpus](https://groups.inf.ed.ac.uk/ami/download/) mono mix at 16 kHz and a local Whisper small model:

```sh
python scripts/benchmark_overlap.py ES2002b.Mix-Headset.wav ami_public_manual_1.6.2.zip /path/to/small
```

We used 16 disjoint 15 s clips from ES2002b. Each clip ran once per setting with a warmed CPU int8 model, four threads, fixed English and no preview. We reused the first two runs for the comparison with 8 s. The buffer setting caps speech before voice activity detection. Pre-emphasis subtracts 0.8 times the previous sample and restores the original RMS level. CPU time includes filtering and session processing, excluding warmup and scoring. All runs reported zero queue drops.

Annotations select clips and score outputs. Within each clip, a reference word counts as overlapping if its interval intersects another speaker's word for positive time. We align normalized text in onset order, preferring diagonal steps, then deletions, then insertions on ties. A match measures text agreement and does not identify which speaker the model heard.

## Can we reduce deletions without adding insertions?

Keep the current settings. Two clips at 1320 s and 420 s accounted for the ten extra insertions with the 8 s window (eight and two respectively). In the first clip, overlap deletions fell from 23 to 5 while exact matches fell from 15 to 11. Counting deletions alone would have overstated the gain.

We tested a 6 s buffer and an 8 s buffer with pre-emphasis. The table counts matches and deletions on overlapping words, and insertions and total errors across all words including controls.

| Clips | Buffer | Matches | Deletions | Insertions | Total errors | CPU seconds |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Original 16 | 4 s | 145 | 262 | 10 | 441 | 255.81 |
| Original 16 | 8 s | 164 | 234 | 20 | 420 | 160.00 |
| Original 16 | 6 s | 156 | 241 | 16 | 427 | 192.66 |
| Original 16 | 8 s filtered | 185 | 237 | 14 | 382 | 153.16 |
| Fresh 6 | 4 s | 54 | 60 | 2 | 110 | 96.94 |
| Fresh 6 | 8 s | 57 | 55 | 1 | 111 | 58.80 |
| Fresh 6 | 8 s filtered | 57 | 55 | 1 | 117 | 57.22 |

All six extra insertions at 6 s came from non-overlapping controls, so we stopped testing that setting. Filtering at 8 s reduced insertions relative to 8 s alone on the original clips, but still exceeded the 4 s baseline. On six disjoint clips from the same meeting (365 words, 121 overlapping), the filter added five errors on the four overlap clips and one on the two controls relative to 8 s alone.

To reproduce the comparisons, append these options to the command above in separate runs. The original clips ran with paired diagnostic drivers using the same settings. The fresh clips ran through the final CLI.

```text
--modes baseline offline8 offline6 pre_emphasis8
--validation --modes baseline offline8 pre_emphasis8
```
