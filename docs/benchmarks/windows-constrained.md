# Windows portable: can a constrained desktop keep up?

The v0.2.7 desktop saved notes and exported them after restart in both short runs. Live text was late or absent. **These are simulated resource limits, not laptop results.** Keep #23 open.

## Short sample

One instrumented run per row on an i9-13900KF workstation with 32 logical processors and 32,486 MiB visible memory. A Windows Job limited the process tree to the listed CPUs and 8,192 MiB of committed memory. This is neither an 8 GB PC nor a measure of resident RAM. Each run used a fresh profile, the bundled English sample, Balanced, Whisper small CPU int8 and local notes. Stop was requested 18 seconds after the first running event.

| Logical CPUs | Launch to ready | First nonempty preview / formal event after running | Stop to saved notes | Reopen to ready | Peak job commit | Host available at start / minimum |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 2 | 16.23 s | Neither before Stop | 2.92 s | 5.17 s | 4,382 MiB | 7,006 / 6,383 MiB |
| 4 | 14.64 s | 16.62 s / 16.62 s | 1.48 s | 5.13 s | 4,424 MiB | 6,892 / 6,440 MiB |

Timing covers events and a History API read, excluding display paint. Launch used a new process, without clearing disk caches. Two and five status events respectively showed maximum observed input backlogs of 0 and 1.5 s. Both last reports showed zero drops and skips, but both were still running. Sparse sampling cannot establish loss-free audio. The shorter queue reading on two CPUs is not evidence of faster processing.

During development, a two-CPU run at 4,096 MiB closed abnormally and a 6,144 MiB run reported an ASR error. Those probes used an earlier harness and do not establish the cause or a minimum RAM requirement.

## Reproduce

Use a trusted, disposable [v0.2.7](https://github.com/armpro24-blip/MeetingBro/releases/tag/v0.2.7) desktop after setup. Close MeetingBro and keep port 8765 free. The harness requires 64-bit Python, pywin32 and psutil (tested with 3.11.5, 311 and 5.9.0). Run from the repository root:

```powershell
python -B scripts/benchmark_windows_package.py 'D:/MeetingBro-0.2.7/desktop' --cpus 2 --commit-mib 8192
```

Replace the example path. The probe copies the desktop without its profile, disables hardware audio and GPU rendering and uses offline defaults. It does not disconnect the host. A successful exit confirms persistence and export; inspect firstPreviewMs and firstFormalMs separately. Null means no nonempty event of that kind before Stop.

On a physical low-memory laptop, disconnect after setup, omit both limits and record CPU and RAM. Start short. Check the actual transcript for omissions before extending to a full meeting or comparing optional local generation.

## PR #51: earlier captions under a memory limit

The portable backend now limits OpenBLAS to one thread and loads the SciPy resampler alongside Whisper and Silero. Whisper settings stay unchanged.

**Same audio input.** With four logical CPUs and an 8,192 MiB job limit, the first preview and formal text arrived together at 10.057 s after running, down from 17.284 s. Peak sampled job commit fell from 4,438 to 2,955 MiB. All five saved segments matched in text and timestamps, including existing errors. This single pair checks output consistency on one sample.

For this comparison only, both disposable copies returned from `WavFileSource.stream` when `start >= 18 * sample_rate` and used a 30 s Stop timer. Ending the stream at the same sample matters because a timed Stop can admit different amounts of speech.

**Timed Stop.** These separate runs use the original 18 s timer and the same host and settings as above. Run `python -B scripts/benchmark_windows_package.py "<verified desktop>" --cpus 2 --commit-mib 8192` with the limits below. Add `--workspace-backend` at revision `91b7b6c` for the PR #51 candidate. Each row represents one fresh profile. Times are in seconds. First text covers both events after running.

| CPUs / job limit (MiB) | Build | Ready | First text | Stop to notes | Reopen | Peak commit (MiB) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 2 / 8192 | v0.2.7 | 18.84 | 17.67 | 5.20 | 5.68 | 4382 |
| 2 / 8192 | Candidate | 16.73 | 11.05 | 2.70 | 7.16 | 2908 |
| 4 / 8192 | v0.2.7 | 16.67 | None | 1.80 | 5.65 | 4425 |
| 4 / 8192 | Candidate | 17.20 | 10.30 | 1.87 | 6.65 | 2950 |
| 2 / 4096 | v0.2.7 | 16.76 | None | Close 1006 | N/A | 4097 |
| 2 / 4096 | Candidate | 17.69 | 10.97 | 2.69 | 7.22 | 2906 |
| 4 / 4096 | v0.2.7 | 15.16 | None | Close 1006 | N/A | 4104 |
| 4 / 4096 | Candidate | 16.68 | 10.26 | 1.68 | 6.16 | 2951 |

At 4,096 MiB both original sessions disconnected. Code 1006 alone cannot identify the cause. All four candidate runs saved notes, reopened History and exported Markdown. At 8,192 MiB the candidate took 1.0 to 1.5 s longer to reopen. A low-memory laptop with live capture and a longer meeting remains untested.

## Faster launch and one provisional caption

The desktop starts importing SciPy and Silero during app setup. Balanced can use shared CPU Whisper once for a display-only draft while speech accumulates. Formal decoding and segmentation stay unchanged.

Use the same 18 s test with `--workspace-backend` and `--commit-mib 4096` for both revisions. Each row is one fresh profile. Times are in seconds. Preview and formal columns measure the first nonempty events after running. Launch times include startup.

| CPUs | Build | Ready | Preview / formal | Launch to preview / formal | Stop to notes | Reopen | Peak commit (MiB) |
| ---: | --- | ---: | --- | --- | ---: | ---: | ---: |
| 2 | PR #51 | 16.69 | 11.01 / 11.01 | 27.76 / 27.76 | 2.54 | 6.73 | 2909 |
| 2 | New | 14.22 | 4.24 / 10.94 | 18.50 / 25.20 | 2.57 | 6.77 | 2909 |
| 4 | PR #51 | 16.14 | 10.08 / 10.08 | 26.25 / 26.25 | 1.53 | 6.15 | 2946 |
| 4 | New | 13.13 | 3.34 / 10.06 | 16.50 / 23.23 | 1.69 | 6.15 | 2944 |

The draft appeared about 6.7 s before formal text. Total job CPU time rose by 4.6 and 5.4 CPU-seconds on two and four CPUs respectively. Stop took 0.03 and 0.17 s longer. An earlier Stop during the draft could wait for that decode to finish.

The fixed 18 s input check above also passed on two CPUs at 4,096 MiB. All five saved segments matched PR #51 in text and timestamps, including existing recognition errors.
