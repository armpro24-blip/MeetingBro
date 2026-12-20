# LLM Provider Configuration

For notes without a key, select **Offline only** or [use an installed Ollama model](#5-ollama). For a compatible cloud provider, use Settings or these environment variables:

```env
MEETINGBRO_LLM_API_KEY=your_api_key_here
MEETINGBRO_LLM_BASE_URL=https://api.openai.com/v1
MEETINGBRO_LLM_MODEL=gpt-4o-mini
```

**If you leave these unset**, MeetingBro still works: transcription runs locally via Whisper,
and summaries fall back to local heuristics (bullet-point extraction without LLM quality).

---

## Provider Options

### 1. OpenAI

The reference provider. All other providers listed here are compatible with the same API format.

| | |
|---|---|
| Sign up | https://platform.openai.com/signup |
| API keys | https://platform.openai.com/api-keys |
| Pricing | https://openai.com/api/pricing |
| Data policy | https://openai.com/policies/api-data-usage-policies |

**Recommended model:** `gpt-4o-mini` — good quality at low cost. Use `gpt-4o` for better summarization of long or complex meetings.

```env
MEETINGBRO_LLM_API_KEY=sk-...
MEETINGBRO_LLM_BASE_URL=https://api.openai.com/v1
MEETINGBRO_LLM_MODEL=gpt-4o-mini
```

**Notes:**
- Pay-per-use pricing. New accounts may receive trial credits — check the dashboard.
- Meeting summaries and translations involve relatively short text prompts; typical session cost is in the low cents range with `gpt-4o-mini`.
- Audio and transcription never leave your machine; only the text transcript is sent to the LLM.

---

### 2. OpenRouter

An aggregator that routes to 200+ models from OpenAI, Anthropic, Meta, Mistral, and others through a single API. Useful if you want to switch models without changing infrastructure.

| | |
|---|---|
| Sign up | https://openrouter.ai |
| API keys | https://openrouter.ai/keys |
| Pricing | https://openrouter.ai/models (per-model) |
| Data policy | https://openrouter.ai/privacy |

```env
MEETINGBRO_LLM_API_KEY=sk-or-v1-...
MEETINGBRO_LLM_BASE_URL=https://openrouter.ai/api/v1
MEETINGBRO_LLM_MODEL=openai/gpt-4o-mini
```

**Model name format:** `provider/model-name`, e.g.:
- `openai/gpt-4o-mini`
- `anthropic/claude-3-haiku`
- `meta-llama/llama-3.1-8b-instruct`
- `mistralai/mistral-small`

**Notes:**
- Some models on OpenRouter are available with a free rate-limited tier — see https://openrouter.ai/models?q=free for the current list.
- Pricing and availability change frequently; verify before choosing a model for production use.

---

### 3. Groq

A cloud inference service focused on very fast response times (low-latency LLM inference via custom hardware). Good for meeting use cases where you want summaries to appear quickly.

| | |
|---|---|
| Sign up | https://console.groq.com |
| API keys | https://console.groq.com/keys |
| Pricing | https://console.groq.com/settings/billing |
| Supported models | https://console.groq.com/docs/models |

```env
MEETINGBRO_LLM_API_KEY=gsk_...
MEETINGBRO_LLM_BASE_URL=https://api.groq.com/openai/v1
MEETINGBRO_LLM_MODEL=llama-3.1-8b-instant
```

**Notes:**
- Groq has historically offered a free tier with rate limits. Check current plan details at the link above.
- Models available through Groq are open-weight models (Llama, Mixtral, Gemma); the quality for structured summaries is generally good.
- Very fast generation speed compared to other providers.

---

### 4. Mistral AI

Mistral's own hosted inference for their models. Good for European users who prefer EU-based data processing.

| | |
|---|---|
| Sign up | https://console.mistral.ai |
| API keys | https://console.mistral.ai/api-keys |
| Pricing | https://mistral.ai/technology/#pricing |
| Data policy | https://mistral.ai/terms |

```env
MEETINGBRO_LLM_API_KEY=...
MEETINGBRO_LLM_BASE_URL=https://api.mistral.ai/v1
MEETINGBRO_LLM_MODEL=mistral-small-latest
```

**Notes:**
- Models are hosted on EU servers, which may be relevant for GDPR compliance.
- `mistral-small-latest` offers a good price-to-quality trade-off for summarization.
- Check the console for any available free-tier or trial credits.

---

### 5. Ollama

1. Start [Ollama](https://ollama.com/download) on this computer. Install a local chat model from the [library](https://ollama.com/library) if you need one. This separate download uses disk space and bandwidth.

   **Before downloading:** Qwen2.5 0.5B is a 398 MB example. In one Windows CPU test, the Ollama service and runner used about 574 MiB of memory after a short synthetic meeting. This excludes Whisper and the desktop app. Longer contexts can require more. On a constrained computer, start with **Offline only**.

2. In MeetingBro Settings, choose **Local Ollama** and **Find installed models**. Select a model, test the connection and save between recordings.
3. Try a sample meeting. Check live drafts against the transcript, especially names and numbers. For final notes, Ollama selects up to ten excerpts from up to thirty candidates. The app supplies their original text and times. Invalid selections fall back to offline excerpts.

MeetingBro connects directly to a trusted local server at `127.0.0.1:11434`. It checks installed model metadata before sending meeting text. Cloud models and translation are unavailable in this mode. If no compatible model appears, check that Ollama is running with a local chat model, or select **Offline only** for timestamped excerpts.

---

### 6. Together AI

A cloud inference platform with a wide model selection and competitive pricing.

| | |
|---|---|
| Sign up | https://api.together.xyz |
| API keys | https://api.together.xyz/settings/api-keys |
| Pricing | https://www.together.ai/pricing |

```env
MEETINGBRO_LLM_API_KEY=...
MEETINGBRO_LLM_BASE_URL=https://api.together.xyz/v1
MEETINGBRO_LLM_MODEL=meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo
```

**Notes:**
- Check the website for any current trial credits for new accounts.
- Good selection of open-weight models at low cost.

---

### 7. AWS Bedrock

Amazon's managed LLM service. It does not expose a native OpenAI-compatible endpoint, but you can front it with a proxy.

**Option A — LiteLLM proxy (recommended for teams):**
```bash
pip install litellm
litellm --model bedrock/anthropic.claude-3-haiku-20240307-v1:0 --port 8080
```
```env
MEETINGBRO_LLM_API_KEY=any_value
MEETINGBRO_LLM_BASE_URL=http://localhost:8080/v1
MEETINGBRO_LLM_MODEL=bedrock/anthropic.claude-3-haiku-20240307-v1:0
```

**Notes:**
- Requires AWS credentials configured via `~/.aws/credentials` or environment variables.
- Useful for enterprise deployments that already use AWS and need to keep data within a VPC.
- LiteLLM documentation: https://docs.litellm.ai/docs/providers/bedrock

---

## Choosing a provider

| Priority | Recommendation |
|---|---|
| Lowest cost | Groq free tier or OpenRouter free models (check current availability) |
| Best quality | OpenAI `gpt-4o` or `gpt-4o-mini` |
| Privacy / no data leaving machine | Ollama (local) |
| EU data residency | Mistral AI |
| Enterprise / existing AWS | AWS Bedrock via LiteLLM |
| Flexible model switching | OpenRouter |

---

## Privacy reminder

Only the **text transcript** is sent to the LLM provider you configure. Audio capture and Whisper transcription run entirely on your machine. If you use a local LLM such as Ollama, no data leaves your device at all.

To verify this, see [app/backend/meetingbro/llm/openai_compatible.py](../app/backend/meetingbro/llm/openai_compatible.py).
