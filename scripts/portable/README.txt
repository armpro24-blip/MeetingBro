MeetingBro for Windows x64

Extract the entire ZIP into a short, writable folder. Open MeetingBro.exe
and choose Download. Use a fresh folder for each version. The launcher
is unsigned. Verify the ZIP against the release checksum and follow
your organization's security policy.

Setup needs internet access, Windows tar, .NET Framework 4.8 and the
Microsoft Visual C++ x64 runtime. Allow 4 GB of free space. The required
first-run download is about 1 GB (including Python, Electron and the
Whisper small model). No separate Python or Node install is needed. Files
come from GitHub, PyPI, PyTorch and Hugging Face. Setup checks SHA-256
before use. If the C++ runtime is missing, see Microsoft's instructions:
https://learn.microsoft.com/en-us/cpp/windows/latest-supported-vc-redist

After setup, open MeetingBro.exe again to work offline. Try the sample
before recording. The default local notes need no API key. A configured
cloud service may receive meeting content.

Optional live captions: between meetings, open Settings and choose
Enable enhanced recognition. This requires at least 8 logical CPUs and
4 GiB of free RAM. Allow another 1 GB of disk space. The first activation
downloads 987 MB from Hugging Face and verifies each file. Qwen3 runs
locally for previews. Whisper produces the transcript and handles previews
when resources are limited. Turning the option off keeps the model.
Model: https://huggingface.co/csukuangfj2/sherpa-onnx-qwen3-asr-0.6B-int8-2026-03-25
Runtime: https://github.com/k2-fsa/sherpa-onnx

Keep the folder private. The desktop/profile directory contains meeting
history and settings. Close the app before backing it up. Never share
a used folder. Share the original ZIP instead.

Upgrade from 0.2.5
Close MeetingBro. Keep the entire old folder and back up desktop/profile
privately (it can include logs, exports and credentials). Set up the new
ZIP in a separate writable folder. Close the new app before recording
anything. Rename its fresh desktop/profile to profile-empty, then copy
the old profile folder into the new desktop as desktop/profile. Reopen
MeetingBro and check History. Do not merge profiles or run both copies.
For rollback, close the new app and reopen the untouched old folder.
New meetings stay in the new folder; export them before reverting.

If setup stops, check free space and connectivity, then retry. If a
partial desktop already exists, preserve that folder and extract the
verified ZIP to a fresh location. Never overwrite an existing profile.

Sources and notices
MeetingBro and bundled sample: https://github.com/armpro24-blip/MeetingBro
See LICENSE and notices/ for MeetingBro, React, React DOM and Scheduler.
Downloaded components: see payload/windows.lock.json for URLs and hashes,
desktop/LICENSE and LICENSES.chromium.html for Electron and Chromium,
desktop/resources/runtime/LICENSE.txt for Python and Lib/site-packages
under that runtime for package metadata and supplied licenses.
Whisper small conversion: https://huggingface.co/Systran/faster-whisper-small
Original: https://github.com/openai/whisper

Whisper MIT License
Copyright (c) 2022 OpenAI

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
