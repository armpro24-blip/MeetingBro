"""Keyless chat with an already installed local Ollama model."""

import json
import re
from http.client import HTTPConnection, HTTPException


def _request(path: str, payload: dict | None = None, *, timeout: int = 4) -> dict:
    # Direct connection: no environment proxy, credentials or redirect handling.
    conn = HTTPConnection("127.0.0.1", 11434, timeout=timeout)
    try:
        if payload is None:
            conn.request("GET", path)
        else:
            conn.request("POST", path, json.dumps(payload), {"Content-Type": "application/json"})
        response = conn.getresponse()
        if response.status != 200:
            raise RuntimeError(f"Local Ollama returned HTTP {response.status}. Check the installed model.")
        data = json.loads(response.read(8 * 1024 * 1024))
        if not isinstance(data, dict) or "error" in data:
            raise ValueError
        return data
    except (OSError, HTTPException, ValueError, RecursionError):
        # Never pass through provider bodies, which can include meeting text.
        raise RuntimeError("Check that Ollama is running at 127.0.0.1:11434 and try again.") from None
    finally:
        conn.close()


def _remote(info: dict) -> bool:
    return any(value and ("remote" in key.lower() or "cloud" in key.lower())
               for key, value in info.items())


def _local_weights(info: dict) -> bool:
    details = info.get("details")
    return (not _remote(info) and isinstance(details, dict) and not _remote(details)
            and details.get("format") in ("gguf", "safetensors"))


def _installed_tags() -> list[str]:
    entries = _request("/api/tags").get("models")
    if not isinstance(entries, list):
        raise RuntimeError("Ollama returned an invalid model list.")
    names = set()
    for entry in entries:
        if not isinstance(entry, dict) or not _local_weights(entry):
            continue
        name = entry.get("name")
        if not isinstance(name, str) or entry.get("model", name) != name:
            continue
        if not re.fullmatch(r"(?:[\w-]+/)?[\w-][\w.-]*(?::[\w.-]+)?", name, re.ASCII):
            continue
        if "cloud" in name.lower() or "remote" in name.lower():
            continue
        names.add(name)
    return sorted(names)


def _local_chat(model: str) -> bool:
    info = _request("/api/show", {"model": model})
    metadata = info.get("model_info")
    capabilities = info.get("capabilities")
    return (_local_weights(info) and isinstance(metadata, dict) and bool(metadata)
            and isinstance(capabilities, list) and "completion" in capabilities)


def installed_models() -> list[str]:
    """Offer only installed models verified for local chat."""
    return [model for model in _installed_tags() if _local_chat(model)]


class OllamaClient:
    def __init__(self, model: str) -> None:
        self.model = model

    def chat(
        self, *, system: str, user: str, max_tokens: int,
        temperature: float = 0.2, schema: dict | None = None,
    ) -> str:
        """Only submit prompts after confirming this tag still has local weights."""
        if not self.model or self.model not in _installed_tags():
            raise RuntimeError("Choose an installed local Ollama model in Settings.")
        if not _local_chat(self.model):
            raise RuntimeError("Choose a local Ollama chat model, not a cloud or embedding model.")
        result = _request("/api/chat", {
            "model": self.model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "options": {"num_predict": max_tokens, "temperature": temperature},
            "stream": False,
            **({"format": schema} if schema is not None else {}),
        }, timeout=90)
        message = result.get("message")
        content = message.get("content") if isinstance(message, dict) else None
        if not isinstance(content, str) or not content.strip():
            raise RuntimeError("Local Ollama returned no text. Check the selected model.")
        return content.strip()
