# Short previews and longer transcription windows

Keep the desktop defaults. On one 38-minute English meeting, longer windows reduced word error rate (WER) to 29.75%, above the 25% target. The experiment did not establish lower latency.

## Continuous replay

Both runs enabled rolling previews of up to 3 s. We compared the [previous 4 s run](buffered-speech.md) with one new replay of the same 7,365 reference words. The 8 s setting controls speech buffering before voice activity detection, not a strict chunk limit. The longest observed formal input was 9.58 s.

| Metric | 4 s buffer | 8 s buffer |
| --- | ---: | ---: |
| Word errors | 2,423 | 2,191 |
| WER | 32.90% | 29.75% |
| Deletions | 1,582 | 1,510 |
| Deletions without overlap (5,659 words) | 788 | 703 |
| Deletions during overlap (1,706 words) | 794 | 807 |
| CPU seconds | 2,349 | 1,972 |

The model made 85 fewer deletions without overlap but 13 more during overlap, for a net reduction of 72. We mark overlap when two speakers' annotated word intervals share positive time. The order of simultaneous words affects alignment, so a deletion does not prove that the microphone missed speech.

The first preview arrived at 8.59 s and the first formal event at 17.49 s. The backend emitted 96 distinct previews. It reported two backlogs and two recoveries, with no source, input or event drops. In 79 of 674 formal events, the reported segment end lay after the event arrived. We therefore withheld median and tail latency rather than treating negative delays as fast responses.

## First text versus first saved segment

We replayed four 15-second clips from the same meeting at capture speed. Each clip started a new session. The desktop baseline used a 4 s speech buffer without shared previews. The candidate enabled previews and doubled the buffer cap to 8 s. The two changes were tested together.

| Clip start (s) | Desktop first saved result (s) | Candidate first preview (s) | Candidate first saved result (s) |
| ---: | ---: | ---: | ---: |
| 495 | 13.70 | 4.97 | 16.20 |
| 465 | 5.45 | 1.92 | 10.44 |
| 1200 | 9.95 | 1.92 | 10.70 |
| 1800 | 6.25 | 1.94 | 16.03 |

Times start at capture and end when the backend emits the event, not when a user sees it. A preview is provisional. The median first preview took 1.93 s, but the first formal result arrived later on all four clips. Processing the clips took 140.4 CPU seconds instead of 68.3. The desktop run at 1800 s produced implausible segment timestamps, so we did not compare end-of-segment latency across clips.

| Clips | Reference words | Desktop edits | Candidate edits | Desktop deletions | Candidate deletions |
| --- | ---: | ---: | ---: | ---: | ---: |
| Difficult (495, 465) | 126 | 54 | 44 | 34 | 27 |
| Comparison (1200, 1800) | 106 | 60 | 33 | 20 | 24 |

Pooled clip WER fell from 49.14% to 33.19%, yet the comparison clips lost more words. The clips are not an independent test set. We scored each separately, minimizing deletions among tied alignments. The continuous replay above prefers diagonal steps, then deletions, then insertions to match the previous analysis. Tie breaking affects deletion counts, not WER.

## Reproduce

Use the [AMI corpus](https://groups.inf.ed.ac.uk/ami/download/) ES2002b mono headset mix at 16 kHz, manual annotations 1.6.2 and a local Whisper small model. Both stages share one warmed CPU int8 model with four threads and fixed English. The backend runs at capture speed without the desktop UI. Only formal segments count toward WER.

```sh
python scripts/benchmark_two_stage.py ES2002b.Mix-Headset.wav ami_public_manual_1.6.2.zip /path/to/small
python scripts/benchmark_two_stage.py ES2002b.Mix-Headset.wav ami_public_manual_1.6.2.zip /path/to/small --full --mode candidate
```

The first command compares the clip modes. The second runs the continuous candidate. For the shared-preview baseline, see [the previous experiment](buffered-speech.md).
