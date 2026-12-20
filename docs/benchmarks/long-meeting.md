# A 38-minute English meeting on CPU

MeetingBro kept all input chunks, but the transcript needed substantial correction. The single-stream word error rate was **46.3%** (3,411 edits for 7,365 reference words). Half the formal segments arrived within **3.86 seconds** of their estimated end. The longest delay was **41.78 seconds**.

| Measure | One paced replay |
|---|---:|
| Audio / elapsed, including final drain | 2,279.75 / 2,279.77 s |
| Formal segments / saved segments | 910 / 910 |
| Formal lag, median / 95th percentile / maximum | 3.86 / 7.50 / 41.78 s |
| Preview attempts / emissions | 102 / 71 |
| Source / input queue / event drops | 0 / 0 / 0 |
| CPU time / mean logical cores in use | 3,229.53 s / 1.42 |
| Process peak working set | 893.3 MiB |

The backend emitted three recognition safeguard events, one backlog warning, one recovery and one silence warning. Audio delivery and recognition quality are separate: zero queue drops still permits missed words. The last reference word ends at 2,165.82 s, leaving almost two minutes for the backend to catch up. Similar elapsed and audio durations therefore say little about delays during speech.

## Test conditions

One full [AMI Meeting Corpus](https://groups.inf.ed.ac.uk/ami/download/) session, ES2002b, four speakers, English, mixed headset signal, mono 16 kHz. The AMI team provides the [WAV](https://groups.inf.ed.ac.uk/ami/AMICorpusMirror/amicorpus/ES2002b/audio/ES2002b.Mix-Headset.wav) and [manual annotations v1.6.2](https://groups.inf.ed.ac.uk/ami/AMICorpusAnnotations/ami_public_manual_1.6.2.zip) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The benchmark converts the annotations into one time-ordered reference.

Windows x64, 32 logical processors, MeetingBro 0.2.5 backend, Python 3.12.16, faster-whisper 1.2.1, CTranslate2 4.9.4. Whisper small used CPU int8 and four inference threads. The Balanced preset used 0.75 s chunks with shared preview enabled and English fixed. The test excluded the desktop UI, microphone, translation, summaries and Qwen3. This run measures the backend on one PC, not the effect of adaptive scheduling or performance on an older laptop.

CPU time and elapsed time start after warmup. Peak memory covers the process lifetime. Formal lag measures event receipt against the recognizer's segment end timestamp, not visible preview latency or the human-annotated end of speech. Word scoring merges manual words by start time (speaker filename breaks ties), retaining fillers and fragments. It orders saved segments by start time, lowercases both texts and replaces punctuation with spaces using the repository scorer. Cross-talk can penalize a different word order. This is a local single-stream metric, not a speaker-attributed AMI leaderboard score.

## Reproduce

Use the backend environment and download the two AMI inputs outside the repository. Set the paths below to the local input files and a complete faster-whisper-small directory. In PowerShell from the repository root:

```powershell
$out = Join-Path $env:TEMP ("meeting-" + [guid]::NewGuid())
python -IB scripts/benchmark_long_meeting.py $wav --model-dir $small --output-dir $out
python -B scripts/score_ami.py $manualZip ES2002b "$out/segments.json"
```

Keep the output directory private. It contains the recognized text as well as an aggregate summary. The two commands separate real-time measurement from scoring so a scoring change needs no new inference.

SHA-256 fingerprints:

- WAV: `977fbf6cd473cfb1984b41755762eea4d7ffdad3fb15adcfdebcb8842163ec66`
- Manual ZIP: `b56e5babb2496b8795deeeda7e71178d7fbc9963f94276cf2a3f4b56ebbc9f9d`
- Model binary: `3e305921506d8872816023e4c273e75d2419fb89b24da97b4fe7bce14170d671`
