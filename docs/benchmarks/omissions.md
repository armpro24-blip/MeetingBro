# Does lowering the speech threshold recover missing words?

**Keep PR53’s 0.30 pre-VAD threshold.** At 0.15, Chinese deletions fell from 150 to 81 and English rap deletions from 63 to 39. But the German-to-English replay gained 18 insertions, and the first saved caption on Chinese qiqiu arrived 8.46 s later.

## Paced public samples

Each pair shows 0.30 → 0.15. Errors include substitutions, deletions and insertions. We scored saved text in timestamp order. First formal measures seconds from capture start to the first formal event, excluding warmup and previews.

| Fixture | Reference units | Deletions | Insertions | Errors | First formal (s) |
|---|---:|---:|---:|---:|---:|
| zh_fast1 | 130 chars | 46 → 46 | 1 → 1 | 76 → 76 | 10.33 → 10.48 |
| zh_raokouling | 140 chars | 57 → 7 | 0 → 1 | 105 → 77 | 19.42 → 10.09 |
| zh_qiqiu1 | 180 chars | 47 → 28 | 0 → 1 | 116 → 98 | 10.77 → 19.23 |
| en_f1_noise | 31 words | 0 → 0 | 0 → 2 | 3 → 5 | 5.89 → 9.77 |
| en_rap1 | 84 words | 63 → 39 | 0 → 1 | 72 → 54 | 13.31 → 13.45 |
| de_de | 14 words | 1 → 1 | 0 → 0 | 2 → 2 | 8.33 → 8.22 |
| mixed_codeswitch | 50 chars | 13 → 10 | 0 → 0 | 25 → 27 | 9.22 → 8.84 |
| English → German | 222 chars | 8 → 40 | 0 → 0 | 9 → 40 | 7.92 → 10.95 |
| German → English | 222 chars | 14 → 0 | 0 → 18 | 19 → 34 | 11.95 → 11.05 |

The two order tests reuse en_f1_noise and de_de back-to-back. Mixed sessions use automatic language detection; other sessions specify the reference language. These references lack word times. The benchmark withholds segment-end lag when the backend corrected timestamps or reported future ends. Only de_de had valid lag for both settings (median/p95 2.59/3.04 → 2.50/2.91 s).

## AMI ES2002b

| Replay | Words | Deletions | Insertions | Errors | Median/p95 delay (s) |
|---|---:|---:|---:|---:|---:|
| Accelerated screen, 465–510 s | 186 | 43 → 41 | 2 → 3 | 61 → 66 | 1.80/3.63 → 1.77/3.39 |
| Paced check, 1190–1220 s | 95 | 25 → 26 | 0 → 0 | 33 → 34 | 8.38/13.33 → 7.02/12.64 |
| Accelerated full meeting | 7,365 | 1,520 → 1,641 | 151 → 152 | 2,215 → 2,282 | 1.61/3.30 → 1.52/3.00 |

For the paced check we measured formal event arrival from the annotated end of each exact word match (62 → 61 matches). First formal arrived at 10.69 → 9.77 s. The two excerpts are disjoint and both belong to the full meeting.

Accelerated delay starts at **delivery of the block containing the annotated end**. It measures processing under backpressure, not live caption latency. The source waits for the input queue to drain between blocks. The continuous 2,279.75 s replays took 423.11 → 391.23 s. We matched 5,301 → 5,235 words across 675 → 674 saved segments. WER rose from 30.07% to 30.98%. Safeguards fired 11 → 4 times. All completed runs reported zero drops.

### Continuous real-time check at 0.30

The first saved caption arrived at **10.27 s**. Across 675 saved segments, formal events arrived a median **7.26 s** after the annotated word end (p95 **12.87 s**, maximum 27.66 s). This covers 5,301 exact matches out of 7,365 reference words (72.0%). Missing and substituted words have no measured delay. We grouped one full alignment by reference onset:

| Minutes | Reference words | Deletions | Timed matches | Median/p95 lag (s) |
|---|---:|---:|---:|---:|
| 0–10 | 1,727 | 340 (19.7%) | 1,245 | 6.99/12.06 |
| 10–20 | 1,961 | 376 (19.2%) | 1,448 | 6.77/11.99 |
| 20–30 | 2,365 | 534 (22.6%) | 1,652 | 7.77/13.32 |
| 30–end | 1,312 | 270 (20.6%) | 956 | 7.54/14.34 |

The 2,279.75 s recording took 2,279.80 s to replay. All 3,040 blocks arrived within 31 ms of schedule. The input backlog peaked at 3.75 s and recovered. We saw eight safeguard notices and zero drops. Error counts matched the accelerated control: 1,520 deletions, 544 substitutions and 151 insertions (30.07% WER). Deletions affected 813/1,706 overlapping words (47.7%) and 707/5,659 other words (12.5%).

**Where words went missing.** A temporary trace recorded the source intervals retained by pre-VAD and the text returned by 284 formal recognition windows before session filtering. Of the 1,520 deleted words, pre-VAD retained the whole annotated interval for 1,253, part for 241 and none for 26. Aligning the window outputs against the same reference found 1,514 of the same deletions, including 1,247 with full pre-VAD coverage. Most omissions were already present at recognition output. These counts cannot separate Whisper’s internal speech detection from decoding or resolve ambiguous matches between speakers. The window outputs had 156 insertions versus 151 in saved text.

## Overlapping speech: does a second decoding path help?

**Keep beam size 1.** Beam size 2 recovered seven more exact matches among 132 overlapping words. Six came from the clip at 405 s. On the paced overlap clip, the first formal caption arrived 0.27 s later and peak backlog rose from 0.75 to 1.50 s.

In the previous paced trace, 809 of 813 overlap deletions were already missing from the recognition output. Pre-VAD retained the whole annotated interval for 726 of those 809. We then checked Whisper’s internal voice filter on three 15 s overlap clips. It kept all 705,088 formal input frames, and the normalized decoder output matched the saved text exactly. At most 14 reference words across the clips lacked full pre-VAD or clip coverage. So at least 66 of 80 baseline overlap deletions occurred with the annotated audio present. This points to recognition of the mixed voices rather than trimming or session filtering on these clips.

| Clip starts (s) | Overlap matches | Overlap deletions | All errors / words | Insertions |
|---|---:|---:|---:|---:|
| Accelerated overlap 405, 420 | 21 → 27 | 54 → 47 | 91 → 82 / 158 | 4 → 4 |
| Accelerated controls 825, 780 | — | — | 19 → 17 / 123 | 0 → 0 |
| Paced overlap 2085 | 21 → 22 | 26 → 24 | 36 → 35 / 68 | 1 → 1 |
| Paced control 1440 | — | — | 6 → 6 / 58 | 0 → 0 |

Pairs show beam 1 → 2 on byte-identical formal inputs with preview and retry settings unchanged. For exact matches common to both runs, median/p95 word-end lag was 7.01/9.99 → 5.93/9.48 s on the paced overlap clip (32 words) and 7.58/10.30 → 7.60/10.31 s on the control (51 words). CPU time across the two paced clips rose from 35.16 to 36.41 s. No drops occurred. These are single pairs from one meeting.

Run `python scripts/benchmark_overlap_decode.py ES2002b.Mix-Headset.wav ami_public_manual_1.6.2.zip /path/to/small` for the accelerated screen. Add `--held` for the disjoint paced clips.

### Can audio energy tell us when to use beam 2?

**Keep beam 1.** The selector chose beam 2 for three of 14 formal windows. It tied beam 1 on errors and deletions in every clip. Fixed beam 2 saved seven errors on the two controls but added one across the four overlap clips.

| First pass | Exact overlap matches / 121 | Overlap deletions | All deletions | Insertions | Errors / 365 | CPU seconds |
|---|---:|---:|---:|---:|---:|---:|
| Beam 1 | 61 | 54 | 84 | 2 | 105 | 92.84 |
| Beam 2 | 59 | 53 | 75 | 1 | 99 | 93.64 |
| Selective | 61 | 54 | 84 | 2 | 105 | 93.03 |

Overlapping voices can fill pauses. Before decoding we chose beam 2 if at least 80% of complete 20 ms frames were within 20 dB of the current window’s 90th-percentile power or louder. Silent windows and windows under one second stayed at beam 1. The selector saw only current samples.

Append `--selective` to the accelerated command above for clips starting at 1125, 1170 and 915 s. Append `--selective --held` for disjoint paced clips at 1290, 1620 and 1470 s. The last clip in each set is a non-overlap control. All three modes received byte-identical formal inputs in rotating order. On the first paced overlap clip, median/p95 lag for 33 common matches was 5.14/8.59 s (beam 1), 7.23/9.17 s (beam 2) and 5.12/8.57 s (selective). Peak paced backlogs were 0.75, 1.50 and 0.75 s respectively. No drops occurred.

## What if the sources are already separate?

**Worth testing for independent inputs such as a local mic and remote feed.** In two controlled overlaps, keeping the tracks separate cut deletions from 35 to 7 at about twice the CPU cost. When the speakers took turns, both methods lost seven words.

| Same 62 words | Errors (WER) | Deletions | Insertions | CPU / elapsed seconds |
|---|---:|---:|---:|---:|
| Overlap, summed | 37 (59.7%) | 35 | 0 | 11.09 / 2.84 |
| Overlap, separate | 7 (11.3%) | 7 | 0 | 21.94 / 5.62 |
| Turns, summed | 9 (14.5%) | 7 | 0 | 16.42 / 4.17 |
| Turns, separate | 8 (12.9%) | 7 | 0 | 21.59 / 5.50 |

Only the mono headset mix was available. We paired four single-speaker excerpts from ES2002b, two distinct speakers per pair. We set each excerpt to 0.025 RMS and played the same samples together (55 words intersected another voice) or end to end, padding to equal duration. Each trial used one warmed CPU model. Separate tracks ran serially in independent sessions. Elapsed time measures accelerated processing, not live caption lag.

We scored saved words per track or in speaking order for summed turns. For the summed overlap, we gave the recognizer credit for any interleaving preserving each speaker’s word order. References served only to prepare fixtures and score outputs. These trials test neither separation from a mix nor real microphone bleed, echo, synchronization or duplicate suppression. Keep the current defaults.

```sh
python scripts/benchmark_source_mix.py ES2002b.Mix-Headset.wav ami_public_manual_1.6.2.zip /path/to/small
```

## Do independent inputs help at capture speed?

**The two approaches made the same number of errors across three clips from real headset recordings.** Separate sessions used 2.1 times as much CPU. Only 10 of 72 words overlapped, compared with 55 of 62 in the controlled overlap above. Keep the current defaults.

| Input | Errors (WER) | Deletions | Insertions | Formal lag p50 / p95 | CPU seconds |
|---|---:|---:|---:|---:|---:|
| Application mix | 19 (26.4%) | 4 | 4 | 4.92 / 8.09 s | 22.11 |
| Concurrent sessions | 19 (26.4%) | 5 | 4 | 4.67 / 8.12 s | 45.92 |

We replayed three 12 s windows from [AMI ES2002b](long-meeting.md#test-conditions) at original levels. Headset 1 represented the microphone. Headset 2 represented remote speech at 216 and 314 s, headset 3 at 2155 s. The windows had 7, 3 and 0 overlapping words respectively. During words spoken by the remote participant alone, microphone RMS was 23, 23 and 13 dB below remote RMS. This includes room noise and possible bleed. Insertions count extra words regardless of cause.

We fed paired 0.75 s blocks through the default `MixedAudioSource` before replay or ran two independent sessions against one clock with a warmed Whisper small model each. Both modes shared the same four logical CPUs. Process CPU excludes model loading and mixing. No blocks dropped. Peak input backlog was 0.75 s in both modes.

We scored saved text in onset order for the mix and against each speaker separately for concurrent sessions. At 314 s the microphone session missed its only word. Formal lag measures time from annotated word end to the saved segment event for the 56 exact matches common to both modes. These single runs use public recordings in place of hardware capture and network audio.

Use [headsets 1–3](https://groups.inf.ed.ac.uk/ami/AMICorpusMirror/amicorpus/ES2002b/audio/) and the AMI manual annotations:

```sh
python scripts/benchmark_paced_inputs.py /path/to/audio ami_public_manual_1.6.2.zip /path/to/small
```

## Can an overlap gate reduce dual recognition cost?

**Keep the gate experimental.** It saved 25.41 CPU seconds over always running both inputs, but one false trigger produced a large insertion spike. Always using separate inputs recovered the most words.

| Input | Errors / 197 (WER) | Deletions | Insertions | Formal lag p50 / p95 | CPU seconds |
|---|---:|---:|---:|---:|---:|
| Mixed | 56 (28.4%) | 38 | 4 | 5.03 / 8.22 s | 65.36 |
| Always dual | 38 (19.3%) | 20 | 4 | 4.95 / 8.11 s | 111.66 |
| Gated | 186 (94.4%) | 30 | 142 | 5.66 / 8.90 s | 86.25 |

Append `--gate` to the paced command above. We reran the three windows and added a solo control at 926 s and two overlap stress cases at 547.6 and 2029.1 s. The stress cases had the longest summed word intersections in a search of 12 s windows on a 0.1 s grid with two available speakers, intact words and no intersection with the four earlier clips. Headset 1 paired with 2 at 547.6 s and 3 for the other additions.

On arrival of each 0.75 s pair, we ran Silero on each block. Intersecting speech spans with a quieter-to-louder RMS ratio of at least 1:4 sent each headset to its own session. Otherwise the first session received the application mix and the second received silence to preserve timing. Process CPU includes detection. We used annotations only for fixture selection and scoring. Each remote word counts once against the session selected at its midpoint, so a fragment recognized on the other stream can count as an insertion. Lag covers 142 common exact matches. Peak backlog reached 2.25 s with always dual and 0.75 s otherwise. No blocks dropped.

Of 96 blocks, 11 contained intersecting words from different speakers. The gate detected three, all at 2029.1 s, with one false alarm (75% precision, 27% recall). Deletions there fell from 13 mixed to five gated. At 547.6 s it missed all four overlap blocks and retained all 19 mixed deletions versus nine always dual. All modes made two deletions and no other errors on the solo control.

Four switches crossed five words, four of which matched. The false alarm at 2155 s sent just one block to the second session, which saved 28 segments. The clip had 138 insertions versus zero in either baseline. This also occurred in the initial four-clip run. These short replays from one meeting expose a risk with isolated fragments. They cannot estimate how often it occurs in live use.

## Can we recover short speech and detect more overlap?

At 2155 s, the secondary session received only block 13 (0.75 s). Whisper kept the whole block after voice activity detection and generated 28 segments extending to 28 s. Only compression (3.18) crossed a suspicion threshold. Average log probability (−0.83) and no-speech probability (0.17) passed, so the two-signal safeguard let the sequence through.

Even the first segment was invented. For inputs up to one Whisper window (30 s), a text segment **starting** at or beyond the input end now triggers one fresh decode without timestamp tokens. A rounded end alone leaves the result intact. The retry recovered “for us” with coarser timing. Clip insertions fell from 138 to one. The routed fragment contains speech also heard in the mix across a switch. This check targets timestamp runaway and cannot detect inventions entirely inside the window.

A 0.75 s silent input returned no text. On two other 0.75 s headset excerpts both versions returned the same text, including “high tech side” on the solo control and an error on “um”. Recovery alone preserved all five other clips’ error counts.

Seven of eight missed overlap blocks lacked a Silero span on at least one side. The experimental context gate includes the previous block in Silero inference and uses the session threshold (0.30 instead of 0.50). It checks intersection and the same 1:4 level ratio only on the current block. No future samples or annotations enter routing.

| Six paced clips | Block recall | Precision | Insertions | Deletions | Errors / 197 (WER) | CPU seconds | Formal lag p50 / p95 |
|---|---:|---:|---:|---:|---:|---:|---:|
| PR59 gated | 3/11 (27%) | 3/4 (75%) | 142 | 30 | 186 (94.4%) | 87.14 | 5.50 / 8.47 s |
| Recovery only | 3/11 (27%) | 3/4 (75%) | 5 | 30 | 49 (24.9%) | 86.50 | 5.51 / 8.58 s |
| Recovery + context | 8/11 (73%) | 8/9 (89%) | 10 | 25 | 52 (26.4%) | 107.41 | 5.47 / 8.56 s |

**Keep dual routing experimental.** Context saved five deletions but added five insertions and three substitutions over recovery alone. It retained the same false alarm. Peak backlog rose from 0.75 to 2.25 s. At 547.6 s deletions fell from 19 to 12 while errors rose from 20 to 22.

We reserved the first disjoint whole-second start with intact words and overlapping B/C or B/D speech (658 s, headsets 1 and 3). All three detected the sole overlap block without false alarms and made nine errors in 21 tokens (42.9%, one insertion, seven deletions). In table order CPU was 19.55 / 19.50 / 19.95 s and median/p95 lag was 4.05/8.87, 4.07/8.77 and 4.08/8.79 s.

We reran the gated trial above with the PR59 adapter and recovery in alternating order, then ran context separately on the same four logical processors. No blocks dropped. Lag uses 152 common matches on the six clips and 13 on the extra clip. Single runs from one meeting cannot resolve small timing differences. To compare the two gates after recovery, append `--context` to the paced command, adding `--reserved` for the extra clip alone.

## Can we accept secondary results without extra insertions?

**Keep dual routing experimental.** Filtering improved word error rate (WER) on six clips but lost more words than PR60 recovery alone. On two held-out clips, context recovered two words without extra insertions. Filtering made no further difference.

| Paced replay | Deletions | Insertions | Substitutions | WER | Formal lag p50 / p95 | CPU seconds |
|---|---:|---:|---:|---:|---:|---:|
| ES2002b, 197 words: recovery | 30 | 5 | 14 | 24.9% | 5.69 / 8.67 s | 91.38 |
| Context | 25 | 10 | 17 | 26.4% | 5.35 / 8.21 s | 103.17 |
| Context + acceptance | 33 | 3 | 10 | 23.4% | 5.35 / 8.21 s | 103.17 |
| ES2002c, 66 words: recovery | 9 | 0 | 1 | 15.2% | 6.26 / 10.16 s | 39.89 |
| Context | 7 | 0 | 1 | 12.1% | 5.23 / 9.08 s | 45.03 |
| Context + acceptance | 7 | 0 | 1 | 12.1% | 5.23 / 9.08 s | 45.03 |

We replayed both PR60 gates once per clip and rescored the same cached context events. At formal delivery, accept a secondary segment if its Whisper confidence exceeds the adapter midpoint (0.5) and no strictly earlier primary event with overlapping audio contains its entire normalized phrase. Confidence is a heuristic. The rule uses neither annotations nor later results. Rejected words retain their original scoring channel.

The filter kept two of four secondary segments on ES2002b. At 314 s it removed four insertions but lost a correct “here” at confidence 0.33. At 547.6 s rejecting a fragment at 0.40 raised deletions from 12 to 19 while removing three insertions and seven substitutions. At 2155 s the accepted “for us” shared “for” with the primary phrase “for lunch”. Both occurrences appear in the reference. No complete phrase triggered duplicate suppression.

We froze the rule before testing another session of the same group. At 121.2 s, the first intact 12 s B/C or B/D overlap window on a 0.1 s grid, both gates missed both overlap blocks. The mix preserved two distinct “okay” replies. To exercise acceptance we added the earliest disjoint B/D window with the greatest summed word overlap, at 1623.4 s. The only secondary result (0.75) included three genuine repetitions of “no”. It arrived 2.59 s before the primary speaker's own “no”. This single decision gives little evidence about false rejections.

Formal lag uses 151 and 56 exact matches common to all three rows per session. CPU and delivery times come from the four-processor paced runs. Acceptance reuses context timings and adds no decode or wait. Local filtering of the cached events took under 1 ms in total. No blocks dropped. Peak backlog reached 0.75 s for recovery and 1.50 s for context.

Append `--context --cache six.jsonl` to the paced command, then run `python scripts/score_secondary.py six.jsonl ami_public_manual_1.6.2.zip`. Repeat with `--held-out --cache held.jsonl` and score that file using ES2002c headsets 1 and 3 for replay. Keep the event caches local: they contain recognized text.

## Can word confidence rescue part of a rejected phrase?

**Keep dual routing experimental.** On the six ES2002b clips fusion recovered one correct token over phrase filtering with the same three insertions. It tied recovery on deletions and cost 29 more CPU seconds. On a new clip it recovered one word without insertions, 13.27 s after the word ended.

| Clip set and method | Deletions | Insertions | Substitutions | WER | Formal lag p50 / p95 (s) | CPU seconds |
|---|---:|---:|---:|---:|---:|---:|
| ES2002b, 197 words: recovery | 30 | 5 | 14 | 24.9% | 5.69 / 8.67 | 91.38 |
| Phrase | 33 | 3 | 10 | 23.4% | 5.35 / 8.21 | 103.17 |
| Fusion | 30 | 3 | 12 | 22.8% | 5.46 / 8.37 | 120.34 |
| ES2002c, prior 66 words: recovery | 9 | 0 | 1 | 15.2% | 6.26 / 10.16 | 39.89 |
| Phrase | 7 | 0 | 1 | 12.1% | 5.23 / 9.08 | 45.03 |
| Fusion | 7 | 0 | 1 | 12.1% | 5.32 / 9.08 | 49.44 |
| ES2002c, 897.1 s, 27 words: recovery | 3 | 0 | 2 | 18.5% | 6.26 / 7.62 | 17.59 |
| Phrase | 6 | 0 | 1 | 25.9% | 5.39 / 6.74 | 15.56 |
| Fusion | 6 | 0 | 1 | 25.9% | 5.39 / 6.74 | 19.64 |
| ES2002c, 1657.1 s, 37 words: recovery | 5 | 0 | 4 | 24.3% | 3.09 / 4.47 | 25.19 |
| Phrase | 5 | 0 | 4 | 24.3% | 3.32 / 4.79 | 29.66 |
| Fusion | 4 | 0 | 4 | 21.6% | 3.32 / 4.79 | 33.64 |

We forced each cached secondary hypothesis onto its routed audio with faster-whisper 1.2.1 alignment, using only complete blocks available at delivery. Fusion keeps a positive-duration word with probability above 0.8. It also keeps words from segments above 0.5 confidence unless two adjacent distinct words both overlap a strictly earlier primary segment containing that sequence. Primary timing is segment-level. Genuine shared phrases can still be suppressed. The shared “for” and all three repeated “no” replies survived.

At 314 s a preliminary word cutoff of 0.5 recovered “here” but inserted “see” (six clips: 30 deletions, 4 insertions, 12 substitutions, 23.4% WER). We raised the cutoff after inspecting those scores and the first three sets. At 547.6 s even the stricter rule accepted “don't” at 0.97. Its two normalized tokens turned deletions into substitutions. At 897.1 s both filters rejected all three correct tokens from a segment at 0.47 confidence.

We chose the two new ES2002c clips in order by greatest summed word overlap among remaining disjoint intact B/D windows on the same grid. Only 1657.1 s was unseen at the final cutoff. Fusion retained “right” from “All right.” The reference served only for clip selection and scoring. One independent decision from the same group gives little evidence of generalization.

Lag uses 151, 56, 20 and 28 common matches, excluding newly recovered words. We reused PR61 paced caches and replayed each new clip once per gate with no drops. Fusion adds measured alignment and filtering CPU to context replay and delays secondary delivery by the measured serial processing time (1.04–1.19 s per event). These estimates exclude contention with live decoding.

Append `--fusion HEADSET_DIRECTORY SMALL_MODEL_DIRECTORY` to the scoring command above. For each new cache replace `--held-out` with `--fresh 897.1` or `--fresh 1657.1` during paced replay.

## Can secondary fusion reuse Whisper's decoder output?

**Keep fusion experimental.** Native word timing saved 12.52 CPU seconds across six clips but added one deletion and raised p95 formal lag. At 2155 s the secondary stream delivered two segments instead of one and triggered a busy warning. The independent pair improved both lag measures at equal WER.

| Clip set and method | Deletions | Insertions | Substitutions | WER | Formal lag p50 / p95 (s) | CPU seconds |
|---|---:|---:|---:|---:|---:|---:|
| ES2002b, 197 words: PR62 live | 30 | 3 | 12 | 22.8% | 5.63 / 8.61 | 128.42 |
| Native | 31 | 3 | 12 | 23.4% | 5.56 / 8.87 | 115.91 |
| ES2002c, 45 words: PR62 live | 7 | 1 | 5 | 28.9% | 4.32 / 7.98 | 35.19 |
| Native | 7 | 1 | 5 | 28.9% | 3.86 / 6.50 | 30.66 |

Of the 154 and 33 common matches, 11 and six came from secondary speech. Their median lag fell from 5.42 to 5.02 s and from 7.04 to 4.74 s respectively. Routing matched, peak backlog reached 2.25 s in both modes and no blocks dropped. Single runs include timing variation: CPU differed by two seconds even at 216 s with no secondary deliveries.

Formal decoding already returns token IDs and segment scores. It disables word timestamps. The separate streaming adapter requests words but discards their probabilities. With faster-whisper 1.2.1 and CTranslate2 4.7.1, an eight-second probe on ES2002b headset 2 at 314 s produced 27 tokens with one encode and one generation in both modes. Enabling `word_timestamps` added one `find_alignment` call on the same encoder output and supplied 20 words instead of zero. This saves an encoder pass over PR62. It still costs an internal alignment and can change segment boundaries and decoder seek.

We enabled that option only on secondary formal windows, including retries. The benchmark requires each delivered segment to match one decoded result by text and confidence and checks word coverage. Both arms use PR62's unchanged fusion rule and earlier primary events. A serial worker now processes deliveries during paced replay. PR62 re-encodes each delivered segment on a third warmed model. Native fusion uses the secondary decoder's words. CPU covers both sessions and the worker. Lag runs from reference word end to primary arrival or completed secondary fusion, on common exact matches.

We alternated order on the six ES2002b pairs. Before decoding we selected the next disjoint ES2002c window at 575.3 s by the same B/D overlap criterion. References served only for selection and scoring. Run `python scripts/benchmark_decoder_fusion.py HEADSET_DIRECTORY ami_public_manual_1.6.2.zip SMALL_MODEL_DIRECTORY` and repeat with `--independent`.

## When can fusion skip alignment?

On four cached ES2002b secondary deliveries, re-encoding took 14.50 of 17.14 CPU seconds in PR62 fusion. We can skip that pass when segment confidence exceeds 0.5 and no earlier primary event shares a normalized pair of consecutive tokens. Every word then passes PR62's segment rule: suppressing a copy requires two adjacent words, each containing at least one normalized token. We use faster-whisper's own word splitting and retain full alignment whenever the text check is inconclusive.

| Paced replay | D / I / S | WER | Formal lag p50 / p95 (s) | CPU seconds | Alignments skipped |
|---|---:|---:|---:|---:|---:|
| ES2002b, 197 words: PR62 live | 30 / 3 / 12 | 22.8% | 5.63 / 8.62 | 121.88 | 0/4 |
| Conditional | 30 / 3 / 12 | 22.8% | 5.57 / 8.61 | 116.58 | 1/4 |
| ES2002c, 45 words: PR62 live | 7 / 1 / 5 | 28.9% | 4.16 / 7.90 | 34.70 | 0/2 |
| Conditional | 7 / 1 / 5 | 28.9% | 3.79 / 6.07 | 32.91 | 1/2 |

Both streams produced identical normalized tokens across arms on all seven pairs. A native timing replay at 2155 s reproduced the extra deletion: “for” lost “us”. Both PR62 and conditional fusion kept “for us” there and “here” at 314 s. On the separate cached ES2002c reply at 1623.4 s, conditional fusion matched the aligned text exactly, including all three “no” tokens.

Append `--lazy` to both live commands above. We ran arms sequentially on the same four logical processors, alternating order across the six clips. Routing matched, peak backlog reached 2.25 s and neither arm dropped blocks or reported busy warnings. Formal lag covers 155 and 33 common matches. The six-clip p95 difference was only 16 ms in one paired run. Keep defaults unchanged.

## Can alignment reuse the latest secondary encoding?

Exact reuse saved **zero encoder calls** across seven live AMI pairs. The decoder applies voice activity detection to a formal window. PR64 aligns the delivered segment against its slice of routed audio. These boundaries can differ. None of the four alignment requests matched the latest secondary features.

| Paced replay | Decoder / alignment encodes | D / I / S | WER | Formal lag p50 / p95 (s) | CPU seconds |
|---|---:|---:|---:|---:|---:|
| ES2002b, 197 words: PR64 lazy | 6 / 3 | 30 / 3 / 12 | 22.8% | 5.85 / 8.93 | 117.48 |
| Exact reuse | 6 / 3 | 30 / 3 / 12 | 22.8% | 5.46 / 8.49 | 112.86 |
| ES2002c, 45 words: PR64 lazy | 2 / 1 | 7 / 1 / 5 | 28.9% | 4.00 / 6.34 | 33.84 |
| Exact reuse | 2 / 1 | 7 / 1 / 5 | 28.9% | 3.74 / 6.05 | 33.14 |

Both streams matched in normalized tokens and routing across arms. Both kept “for us” at 2155 s and “here” at 314 s. A separate live ES2002c replay at 1623.4 s kept all three “no” replies. Each arm skipped alignment for that reply.

Use `--reuse` in place of `--lazy` in both commands above. We ran one serial pair per clip with the same affinity and alternating order as above. Lag covers 155 and 33 common matches. The counters measure actual secondary encoder calls below the retry cache. The benchmark holds one extra state per clip and requires identical feature shape, dtype and bytes. A mismatch falls back to PR64 alignment, including after retries.

As a positive control we fed the same 12 seconds of ES2002c headset 3 at 1623.4 s to the encoder and aligner with the fixed text “test alignment”. Reuse eliminated one alignment encode and preserved every word, timestamp and probability. With zero hits in paced replay, reuse cannot explain the timing differences. Keep application defaults unchanged.

## Reproduce

Run each command with the default and again with `--threshold 0.15`. For the AMI screen append `--start 465 --seconds 45`; for the paced excerpt append `--start 1190 --seconds 30 --paced`. For full real-time totals append only `--paced` to the default AMI command.

```sh
python scripts/benchmark_multilingual.py /path/to/small
python scripts/benchmark_omissions.py ES2002b.Mix-Headset.wav ami_public_manual_1.6.2.zip /path/to/small
```

One run per setting on Windows with four logical processors per process, warmed local Whisper small CPU int8, four threads, Balanced, shared opening preview enabled, 8 s speech cap and safeguards on. Each pair used the same processor set. Concurrent work on other processors varied. The benchmarks use real sessions and temporary databases. AMI uses English and [onset-ordered alignment](overlap.md); the short multilingual scorer prefers fewer deletions on edit ties.
