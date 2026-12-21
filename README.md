<div align="right">
  English | <a href="README.zh-CN.md">简体中文</a>
</div>

# MeetingBro

**Live captions for the meeting. Searchable quotes for what comes next.**

MeetingBro transcribes computer audio or your microphone locally with Whisper. Follow English, Chinese and German conversations in Zoom, Teams, Meet or in person. Use local summaries or connect a cloud provider.

**Watch MeetingBro in action (20 seconds)**

https://github.com/user-attachments/assets/54111a42-2e80-416f-9ee5-1402a68e3cd7

**[Windows x64 portable app](https://github.com/armpro24-blip/MeetingBro/releases/latest)** · [Offline browser demo](https://github.com/armpro24-blip/MeetingBro/releases/download/demo-v1/MeetingBro.html) · [Run from source](#quick-start)

**Windows:** Extract the ZIP, open `MeetingBro.exe` and choose **Download**. The launcher is unsigned. First use downloads about 1.1 GB and needs 4 GB of free space. Then choose **Try sample** to transcribe audio offline without an API key.

**Optional live captions:** Between meetings, choose **Settings → Enable enhanced recognition**. The Windows portable app checks for at least 8 logical CPUs and 4 GiB of free RAM before downloading the [Qwen3 preview model](https://huggingface.co/csukuangfj2/sherpa-onnx-qwen3-asr-0.6B-int8-2026-03-25) (987 MB). Qwen3 supplies live captions. Whisper still produces the transcript. On a constrained computer the app can use Whisper alone. Turning the option off keeps the verified model for offline reuse.

**Friday or Monday?** Open `MeetingBro.html` in your browser and search for `Montag`. The two hits show who proposed the change and who agreed. Choose **Copy quote** to keep the original words, speaker and timestamp.

<a href="https://github.com/armpro24-blip/MeetingBro/releases/download/demo-v1/MeetingBro.html">
  <picture>
    <source media="(max-width: 1024px)" srcset="docs/meeting-search-mobile.png">
    <img src="docs/meeting-search.png" alt="Searching for Montag finds Lin’s Chinese proposal and Maya’s English confirmation with German translations">
  </picture>
</a>

The demo uses a fictional transcript and prepared translations. It needs no installation, microphone or API key. To try speech recognition, use **Try sample** in the desktop app.

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![CI](https://github.com/armpro24-blip/MeetingBro/actions/workflows/ci.yml/badge.svg)](https://github.com/armpro24-blip/MeetingBro/actions/workflows/ci.yml)

---

## What can MeetingBro do?

| Feature | Details |
|---|---|
| **Live transcription** | Real-time speech-to-text using Whisper, running locally on your machine |
| **Live subtitles** | Optional translated subtitles for Chinese, English, and German |
| **Live translation** | Automatic translation between Chinese, English, and German |
| **Rolling summary** | AI-generated summary of the last 3–5 minutes, refreshes automatically |
| **Meeting Board** | Cumulative overview: topics, decisions, action items, open questions |
| **Exportable notes** | Export full transcript, summary, and notes to Markdown files |
| **Meeting history** | Open a meeting, search its transcript and saved translations, then copy timestamped quotes or export the full record. |
| **Fast live captions** | Optional streaming preview shows captions in ~1.5 s instead of waiting for the full segment — no extra model needed |
| **System audio capture** | Capture any meeting platform's audio (Windows native; macOS/Linux with loopback setup) |
| **Microphone capture** | Works on Windows, macOS, and Linux (in-person meetings) |
| **Local or cloud LLM** | Use OpenAI, Groq, Ollama, or any OpenAI-compatible API for summaries |

> **Start without an API key.** Choose **Try sample**. When the session ends, review timestamped excerpts for possible decisions and follow-ups. Check the original words before treating a suggestion as an assignment.

---

## Who is this for?

- Students attending online lectures who want automatic notes
- Professionals who attend meetings in a second language
- Researchers who need multilingual transcripts
- Privacy-conscious users who want local-first AI tools
- Developers who want to build on or extend a local meeting assistant

---

## Before you start

**If you install from source:**

- You will need to type a few commands in a terminal (command prompt). The instructions are step-by-step.
- **Windows is the easiest platform** right now. On Windows, MeetingBro can capture system audio (everything your speakers play), so it works with any meeting platform automatically.
- On **macOS and Linux**, microphone capture works. For online meetings, system audio capture is supported with the right setup: macOS uses a virtual loopback device plus a Multi-Output Device, and Linux uses PulseAudio/PipeWire loopback.
- **Whisper models download automatically on first run.** The `small` model is about 460 MB. This happens once and is saved to your disk.
- **MeetingBro has three runtime modes**: `Summary only` for weaker devices, `Balanced` for most laptops/desktops, and `Performance` for stronger machines that can trade more compute for more aggressive realtime behavior.
- **Speech language is separate from runtime mode.** Set `Speech = Auto` for mixed-language meetings; set a specific speech language when the meeting stays in one language and you want tighter recognition.
- **Fast live captions work out of the box.** On capable machines the `whisper-streaming` preview lane shows captions in ~1.5 s (vs several seconds for the full segment) using the Whisper model you already have — no extra download. These live captions trade a little accuracy for speed and are corrected by the main transcript.
- **The Qwen3 preview model is optional** (987 MB) and is *not* required for fast captions (streaming covers that). Most users should start without it; it's an alternative preview backend for those who specifically want it.
- **On a slower laptop**, choose **Offline only** in Settings. Whisper handles transcription locally. MeetingBro extracts quotes without running a second model.

---

## Quick Start

To run from source, use the scripts below or follow the [manual instructions](#step-by-step-installation).

**Windows (PowerShell):**
```powershell
.\scripts\install.ps1
.\scripts\start.ps1
```

**macOS / Linux:**
```bash
chmod +x scripts/install.sh scripts/start.sh
./scripts/install.sh
./scripts/start.sh
```

These scripts will:
- Check that Python 3.12+ and Node.js 20+ are installed.
- Create a Python virtual environment in `app/backend/.venv`.
- Install backend dependencies (`pip install -e .`).
- Copy `.env.example` to `app/backend/.env` if one does not exist.
- Install frontend dependencies (`npm install`).
- Start the backend (default port 8765; override with `BACKEND_PORT`).
- Start the frontend dev server (`npm run dev`).

Press `Ctrl+C` in the terminal to stop both services together.

> **Port note:** MeetingBro backend listens on **8765** by default. The scripts let you override this with the `BACKEND_PORT` environment variable, but the frontend code also defaults to 8765. Unless you intentionally change the frontend configuration, leave `BACKEND_PORT` unchanged.

### Configure inside the app (no terminal, no .env editing)

The desktop app is designed so a non-technical user can set everything up from the UI:

- **Automatic backend** — the Electron app starts (and stops) the Python backend for you. While it warms up — including the first-run speech-model download — you see a "Starting / Preparing the speech model" screen instead of a blank window. If the backend can't start, the screen shows the error with **Retry** and **View log**. (If a backend is already running, the app attaches to it instead of launching a second one.)
- **Settings** lets you choose offline notes, an installed Ollama model or a compatible API. Save changes between recordings to restart the backend.
- **Audio device picker** — choose the exact microphone or system-output device next to the Capture selector.
- **Clear feedback** — if AI summaries silently fall back (e.g. a rejected API key), a banner tells you and links straight to Settings.

> The in-app backend launcher uses `app/backend/.venv`, which **must be a Python 3.12+ environment** (run `scripts/install.ps1` / `install.sh` with Python 3.12 to create it). If your `.venv` was created with an older Python, recreate it, or simply start the backend yourself (e.g. in your own env) and the app will attach to it.

### Linux setup

```bash
# Audio dependencies
sudo apt install portaudio19-dev libportaudio2

# Optional: install the Qwen3 ASR preview backend
pip install sherpa-onnx
pip install huggingface_hub
python -c "from huggingface_hub import snapshot_download; snapshot_download(repo_id='csukuangfj2/sherpa-onnx-qwen3-asr-0.6B-int8-2026-03-25', local_dir='models/sherpa-onnx-qwen3-asr-0.6B-int8-2026-03-25')"

# Electron sandbox permissions may be required on some Linux systems
sudo chown root:root app/frontend/node_modules/electron/dist/chrome-sandbox
sudo chmod 4755 app/frontend/node_modules/electron/dist/chrome-sandbox

npm run dev
```

### macOS setup

```bash
brew install portaudio
brew install --cask blackhole-2ch

# Optional: install the Qwen3 ASR preview backend
pip install sherpa-onnx
pip install huggingface_hub
python -c "from huggingface_hub import snapshot_download; snapshot_download(repo_id='csukuangfj2/sherpa-onnx-qwen3-asr-0.6B-int8-2026-03-25', local_dir='models/sherpa-onnx-qwen3-asr-0.6B-int8-2026-03-25')"

python3 -m pip install sounddevice
```

Then open **Audio MIDI Setup** and create a `Multi-Output Device`:

1. Click `+` → `Multi-Output Device`
2. Enable `BlackHole 2ch`
3. Enable your speakers or headphones
4. In `System Settings > Sound > Output`, select the new `Multi-Output Device`
5. In MeetingBro, choose `System Audio` / `loopback`

If you want to verify that macOS sees the virtual input, run:

```bash
python3 scripts/list_audio_devices.py
```

You should see a device like `BlackHole 2ch` with `max_in > 0`.

If you no longer need system audio after a meeting, switch the macOS output back to your normal speakers or headphones.


### Choose the right mode first

MeetingBro is easier to use if you pick a runtime mode based on your machine instead of turning random switches on and off.

| Mode | Best for | What it does |
|---|---|---|
| **Summary only** | Lower-end or older machines | Hides live transcript, minimizes realtime work, keeps transcript processing focused on generating summaries and final notes |
| **Balanced** | Most users | Best default tradeoff between responsiveness, transcript quality, subtitles, and summaries |
| **Performance** | Stronger CPUs/GPUs, mostly English meetings | Uses a more aggressive, quality-biased realtime configuration and expects more available compute |

Recommended starting point:

- If your machine struggles or the transcript falls behind, start with **Summary only**.
- If your machine is average and you want the normal MeetingBro experience, use **Balanced**.
- If your machine is strong and you want the most aggressive live behavior, try **Performance**.

Language choice is separate:

- Set **Speech = Auto** for multilingual meetings.
- Set **Speech = English / Chinese / German** for mostly single-language meetings.

---

## Step-by-step installation

### Requirements

| Tool | Version | How to get it |
|---|---|---|
| **Python** | 3.12 or later | [python.org](https://www.python.org/downloads/) or via Conda |
| **Conda** | any recent | [docs.conda.io](https://docs.conda.io/en/latest/miniconda.html) (Miniconda recommended) |
| **Node.js** | 18 or later | [nodejs.org](https://nodejs.org/) |
| **Git** | any | [git-scm.com](https://git-scm.com/) |

### Step 1 — Clone the repository

```bash
git clone https://github.com/armpro24-blip/MeetingBro.git
cd MeetingBro
```

### Step 2 — Create a Python environment

```bash
conda create -n MeetingBro python=3.12 -y
conda activate MeetingBro
```

You will need to run `conda activate MeetingBro` every time you open a new terminal to work on MeetingBro.

### Step 3 — Install the backend

```bash
cd app/backend
pip install -e "."
```

**Windows only** — install the WASAPI loopback helper library:

```bash
pip install "soundcard>=0.4"
```

This lets MeetingBro capture audio from Zoom, Teams, and other apps without any plugin.

Go back to the project root:

```bash
cd ../..
```

### Step 4 — Configure

Copy the configuration template:

```bash
# macOS / Linux
cp .env.example .env

# Windows (PowerShell)
Copy-Item .env.example .env

# Windows (Command Prompt)
copy .env.example .env
```

Open `.env` in any text editor. The defaults work without changes, but if you want AI summaries, add your LLM key (see [LLM setup](#llm-setup-for-ai-summaries) below).

### Step 5 — (Optional advanced) Download the Qwen3 preview model

This step is optional and not required for normal use. Start without it unless you are specifically testing the dedicated fast-preview path on a stronger machine.

```bash
pip install sherpa-onnx
pip install huggingface_hub

huggingface-cli download csukuangfj2/sherpa-onnx-qwen3-asr-0.6B-int8-2026-03-25 --local-dir models/sherpa-onnx-qwen3-asr-0.6B-int8-2026-03-25
```

If `huggingface-cli` is not on your PATH, use:

```bash
python -c "from huggingface_hub import snapshot_download; snapshot_download(repo_id='csukuangfj2/sherpa-onnx-qwen3-asr-0.6B-int8-2026-03-25', local_dir='models/sherpa-onnx-qwen3-asr-0.6B-int8-2026-03-25')"
```

The model is about 987 MB and downloads once.

If you do not want the extra preview model, skip this step — fast live captions still work via the default `whisper-streaming` lane (no download). To pin the preview backend explicitly, set one of these in your `.env`:

```env
# whisper-streaming = fast captions reusing the main Whisper model (default when no Qwen model is present)
# qwen3             = use the optional Qwen3 model downloaded above
# whisper           = a dedicated Whisper preview model
MEETINGBRO_PREVIEW_ASR_BACKEND=whisper-streaming
```

### Step 6 — Install the frontend

```bash
cd app/frontend
npm install
cd ../..
```

---

## LLM setup for AI summaries

**Offline only** extracts original quotes with timestamps. It does not rewrite speech or translate. The default uses offline notes unless a provider is already configured.

**Local Ollama** drafts live summaries and transcript revisions. For final notes it selects timestamped quotes, leaving owners and due dates unassigned. Start [Ollama](https://ollama.com/download) with a local chat model installed. Open **Settings > Local Ollama > Find installed models**, select the model, test the connection and save. This mode leaves translation off. If the machine struggles with two models, switch back to offline notes.

**With a key:** the easiest way is the in-app **Settings (⚙)** panel — paste your key, pick a provider preset, and click **Test connection**. Or set these three lines in your `.env` file:

```env
MEETINGBRO_LLM_API_KEY=your_api_key_here
MEETINGBRO_LLM_BASE_URL=https://api.openai.com/v1
MEETINGBRO_LLM_MODEL=gpt-4o-mini
```

Compatible providers include OpenAI, Groq, Mistral AI, OpenRouter and Together AI.

→ **See [docs/llm-providers.md](docs/llm-providers.md) for full setup instructions for each provider.**

> **Privacy:** A cloud provider receives meeting text and prompt context, which may include names and vocabulary hints. Choose **Offline only** to keep notes independent of any model service.

---

## Running MeetingBro

Always start the backend first, then the frontend.

### Backend

```bash
conda activate MeetingBro
cd app/backend
meetingbro-backend
```

You should see output like:

```
INFO:     Started server process
INFO:     Uvicorn running on http://127.0.0.1:8000
```

### Frontend

In a new terminal:

```bash
cd app/frontend
npm run dev
```

The Electron window opens automatically. If it does not, open your browser and go to `http://localhost:5173`.

---

## First successful run checklist

> **Just want to see it work?** Click **▶ Try sample** (next to Start). It replays
> a bundled demo clip through the full transcribe → summarize pipeline — no
> microphone, meeting, or loopback setup required. Best way to confirm your
> install before configuring real audio capture.

Before starting a session, verify:

- [ ] Backend is running (see terminal output above)
- [ ] Electron window has opened
- [ ] Audio device is selected in the UI
- [ ] For online meetings: select "System Audio" (macOS needs `BlackHole` + `Multi-Output Device`; Linux needs a loopback monitor)
- [ ] For in-person meetings: select your microphone

Click **Start Session** and speak a few words. You should see text appear in the transcript panel within a few seconds.

Before your first real meeting, choose a mode that matches your device:

- **Summary only** if you care more about final notes than live transcript.
- **Balanced** if you want the standard experience.
- **Performance** if your machine is strong and you want the heaviest realtime setup.

If the Whisper model hasn't been used before, the first transcription may take 10–30 seconds while the model loads. Subsequent transcriptions are faster.

---

## How it works

MeetingBro captures audio from your computer and processes it through a local pipeline:

```
Audio source (mic or system audio)
    ↓ Voice Activity Detection (VAD)
    ↓ Whisper ASR  (authoritative transcript)
    ↓ Streaming preview lane (fast live captions; whisper-streaming by default, or Qwen3)
    ↓ Speaker diarization (optional)
    ↓ Translation (optional, via LLM)
    ↓ Summarization (optional, via LLM)
    ↓ Live UI (transcript + summaries)
    ↓ Export (Markdown files)
```

In the default setup, Whisper is the main (authoritative) engine. Fast live captions come from a **streaming preview lane** that re-decodes the growing audio window and commits a stable prefix (LocalAgreement) — by default this reuses the same Whisper model (`whisper-streaming`, no extra download); the optional Qwen3 model is an alternative preview backend. The main Whisper transcript always corrects the preview.

Two audio capture modes:

- **Online mode** (Windows/macOS/Linux): captures system audio (macOS needs a virtual loopback device such as BlackHole plus a Multi-Output Device)
- **Offline mode** (all platforms): captures microphone — works for in-person meetings

See [docs/architecture.md](docs/architecture.md) for a full technical overview.

---

## Troubleshooting

Common issues and solutions are in **[docs/troubleshooting.md](docs/troubleshooting.md)**.

Quick checks:

1. Run `python scripts/dep_check.py` to verify all dependencies are installed.
2. Run `python scripts/list_audio_devices.py` to see available audio devices.
3. Make sure the backend is running before starting the frontend.

---

## Platform support

| Platform | Microphone | System audio | Notes |
|---|---|---|---|
| Windows 10/11 | ✅ | ✅ | Full support |
| macOS | ✅ | ⚠️ | System audio needs `BlackHole` (or similar) plus a `Multi-Output Device` |
| Linux | ✅ | ⚠️ | System audio via PulseAudio/PipeWire loopback (manual setup) |

See [docs/platform-support.md](docs/platform-support.md) for detailed instructions per platform.

---

## Frequently asked questions

See **[docs/faq.md](docs/faq.md)** for answers to common questions.

---

## Contributing

See **[CONTRIBUTING.md](CONTRIBUTING.md)** for how to set up a development environment, run tests, and submit pull requests.

---

## Documentation index

| Document | Contents |
|---|---|
| [README.md](README.md) | This file — overview and quick start |
| [docs/llm-providers.md](docs/llm-providers.md) | How to configure an LLM API key |
| [docs/platform-support.md](docs/platform-support.md) | OS-specific audio setup |
| [docs/architecture.md](docs/architecture.md) | Technical architecture and component overview |
| [docs/troubleshooting.md](docs/troubleshooting.md) | Common problems and solutions |
| [docs/faq.md](docs/faq.md) | Frequently asked questions |
| [docs/roadmap.md](docs/roadmap.md) | Development roadmap |
| [docs/optimization-2026-06.md](docs/optimization-2026-06.md) | 2026-06 accuracy + latency optimization report (what shipped, what didn't, and why) |
| [Overlapping speech](docs/benchmarks/overlap.md) | Compare missed words and insertions across three offline settings |
| [Two-stage caption experiment](docs/benchmarks/two-stage.md) | Preview timing, formal lag and deletion counts by speaker overlap |
| [Speech detection and accuracy](docs/benchmarks/buffered-speech.md) | Full replay, missed words, caption delays and Whisper vs Qwen3 |
| [38-minute meeting on CPU](docs/benchmarks/long-meeting.md) | Word errors, formal caption delays and memory use on one full AMI session |
| [docs/benchmarks/baseline-2026-06.md](docs/benchmarks/baseline-2026-06.md) | Reproducible WER/CER + latency baseline |
| [docs/benchmarks/frontier-latency-accuracy-notes.md](docs/benchmarks/frontier-latency-accuracy-notes.md) | Latency × accuracy frontier findings (why the formal-lane median is structural) |
| [docs/benchmarks/streaming-whisper-2026-06.md](docs/benchmarks/streaming-whisper-2026-06.md) | Streaming-Whisper caption lane benchmark (latency + WER vs the formal lane) |
| [CONTRIBUTING.md](CONTRIBUTING.md) | Development setup and contribution guide |
| [docs/product-principles.md](docs/product-principles.md) | Product and engineering principles |

---

## Suggested GitHub topics

Add these topics to the repository on GitHub for discoverability:

`meeting-assistant` `speech-to-text` `live-transcription` `transcription` `ai-summary` `live-translation` `whisper` `local-ai` `offline-first` `privacy` `electron` `fastapi` `python` `multilingual` `open-source`

---

## License

MIT — see [LICENSE](LICENSE).
