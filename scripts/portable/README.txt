MeetingBro for Windows x64

Extract the entire ZIP into a short, writable folder. Open MeetingBro.exe
and choose Download. Use a fresh folder for each version. The launcher
is unsigned. Verify the ZIP against the release checksum and follow
your organization's security policy.

Setup needs internet access, Windows tar, .NET Framework 4.8 and the
Microsoft Visual C++ x64 runtime. Allow 4 GB of free space. Components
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
