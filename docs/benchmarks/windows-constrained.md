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
