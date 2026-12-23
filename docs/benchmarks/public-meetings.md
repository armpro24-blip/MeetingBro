# Public meeting ASR diagnostic (#13)

Use these short, fixed inputs to locate errors or delays worth investigating. Compare runs within each language. The recordings differ in microphone placement, turn structure and reference conventions.

| Input | Excerpt and reference | Audit |
|---|---|---|
| Mandarin meeting | [AISHELL-4](https://www.openslr.org/111/) test L_R003S01C02, first microphone, [0, 106) s. Order TextGrid intervals across tiers by onset and strip `<sil>` and `<%>`. One long turn dominates. | 285 characters |
| English meeting | [AMI consortium](https://groups.inf.ed.ac.uk/ami/corpus/), [single distant microphone](https://huggingface.co/datasets/edinburghcstr/ami/tree/46f28f2503e2ec48f8867a84eef356c70476beab/sdm) test EN2002a, [300, 420) s. Reconstruct the timeline from 70 fully contained utterances by four speakers. Score in utterance onset order. | 466 words |
| German parliamentary proxy | [VoxPopuli](https://huggingface.co/datasets/facebook/voxpopuli), German test rows 0 through 11, concatenated without gaps, 105.412 s. Use `normalized_text` with `is_gold_transcript` true. Parliamentary transcripts can differ from speech and segment boundaries are force-aligned. | 242 words |

No verified public German conversational or mixed-language meeting with aligned references was available for this run. The German sequence cannot test natural conversation or overlap.

## Where to optimize first

**Trace lost speech through segmentation and decoding first.** Deletions account for 123 of 175 Mandarin edits and 164 of 233 English edits. All three sessions had zero source, input and event drops. Trace annotated speech through the voice activity detector, decoder and persisted text to separate excluded speech from recognition and filtering errors. Compare isolated and overlapping turns: 54 of 70 AMI intervals overlap another speaker for positive time. Utterance ordering can also affect the alignment. Require fewer total edits alongside fewer deletions.

| Paced replay | Error rate | Substitutions / deletions / insertions | First formal (s) | Peak input backlog (s) | Timestamp corrections |
|---|---:|---:|---:|---:|---:|
| Mandarin meeting | 61.40% CER | 52 / 123 / 0 | 11.59 | 2.25 | 2 |
| English meeting | 50.00% WER | 63 / 164 / 6 | 4.91 | 4.50 | 4 |
| German parliamentary proxy | 33.47% WER | 29 / 47 / 5 | 19.20 | 2.25 | 3 |

Each row represents one session on Windows (Core i9-13900KF, Python 3.12.13, faster-whisper 1.2.1, CTranslate2 4.7.1, [small model](https://huggingface.co/Systran/faster-whisper-small/tree/536b0662742c02347bc0e980a01041f333bce120)). We reran the German proxy separately after correcting the FLOAT-to-PCM16 conversion. We scored minimum edits after lowercasing and stripping punctuation, preferring fewer deletions on ties.

**Measure latency against annotated speech ends before tuning the buffer.** First formal time starts at playback onset and includes leading silence. Each session needed timestamp corrections, so the benchmark suppresses formal end-lag percentiles. The English queue recovered after a backlog warning. Profile those bursts alongside short speech windows. Preview timing, sentence-final losses and code switching remain unmeasured. Keep defaults unchanged.

## Local reproduction

Keep recordings, reference text and session databases local. AMI uses [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Apply [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) as stated by OpenSLR for AISHELL-4 despite the [mirror's Apache tag](https://huggingface.co/datasets/AISHELL/AISHELL-4). VoxPopuli lists CC0 and points to the [European Parliament legal notice](https://www.europarl.europa.eu/legal-notice/en/) for source recordings.

Use the MeetingBro benchmark environment with PyArrow (tested with 24.0.0 and SoundFile 0.13.1). Reuse the local AMI fixture in `data/benchmark/real`. If absent, run `python scripts/fetch_ami_fixture.py` with the default `sdm` configuration and datasets 2.21.0 plus librosa. Download the remaining files into an empty directory outside the checkout (about 956 MB). The FLAC prefix covers the full excerpt.

```sh
curl -fL -r 0-19999999 -o "$DATA/zh.flac" https://huggingface.co/datasets/AISHELL/AISHELL-4/resolve/aada72727856313b19d4a030383c426364931dbf/test/wav/L_R003S01C02.flac
curl -fL -o "$DATA/zh.TextGrid" https://huggingface.co/datasets/AISHELL/AISHELL-4/resolve/aada72727856313b19d4a030383c426364931dbf/test/TextGrid/L_R003S01C02.TextGrid
curl -fL -o "$DATA/de.parquet" https://huggingface.co/datasets/facebook/voxpopuli/resolve/42f01879c780b4a2e90ec0b4f616c2ece526e4f1/de/test-00000-of-00001.parquet
python scripts/benchmark_public_meetings.py "$DATA" data/benchmark/real
```

The audit verifies download hashes and prints a SHA-256 digest computed over each mono PCM16 little-endian stream concatenated with its UTF-8 reference. Check that the cached AMI pair matches `2e865eb24cc6371b707f2fa326b397464e9909c4ef2b093e0fa8a2e5224cf491` before comparing results.

For timed replay, append `--small /path/to/local/faster-whisper-small`. Run serially. The balanced profile uses a warmed four-thread CPU int8 model, forced language, shared initial preview and an 8 s segmentation cap. Only persisted formal text counts toward character error rate (Mandarin) or word error rate (English and German). Check drops and backlog before interpreting deletion counts. Formal lag measures time since the model-reported segment end.
