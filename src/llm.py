"""Send prompts to a local Ollama server and return the model's text."""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request

DEFAULT_BASE_URL = "http://localhost:11434"
DEFAULT_MODEL = "gemma3:1b"
TIMEOUT_SECONDS = 180  # the first call can be slow while the model loads


class LLMError(Exception):
    """Raised when the model server cannot be reached or returns an error."""


def get_settings() -> tuple[str, str]:
    """Read the server address and model name from environment variables."""
    base_url = os.environ.get("LLM_BASE_URL", DEFAULT_BASE_URL).rstrip("/")
    model = os.environ.get("LLM_MODEL", DEFAULT_MODEL)
    return base_url, model


def _post(base_url: str, model: str, body: dict) -> dict:
    """POST one request to Ollama's /api/generate and return the decoded reply."""
    request = urllib.request.Request(
        f"{base_url}/api/generate",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=TIMEOUT_SECONDS) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:  # must come before URLError, its parent class
        detail = exc.read().decode("utf-8", errors="replace")
        error = LLMError(f"Model server returned HTTP {exc.code} for model '{model}': {detail}")
        error.status = exc.code
        raise error from exc
    except urllib.error.URLError as exc:
        raise LLMError(
            f"Cannot reach the model server at {base_url}. "
            f"Is Ollama running? Details: {exc.reason}"
        ) from exc
    except TimeoutError as exc:
        raise LLMError(f"Model '{model}' did not reply within {TIMEOUT_SECONDS} seconds") from exc
    except json.JSONDecodeError as exc:
        raise LLMError("Model server returned a response that is not valid JSON") from exc


def generate(
    prompt: str,
    base_url: str | None = None,
    model: str | None = None,
    schema: dict | None = None,
) -> str:
    """Send one prompt to Ollama and return the complete response text.

    Temperature is 0 so the same question gives the same answer every run.
    `schema` is a JSON schema: Ollama then forces the reply to contain exactly those
    keys, which small models otherwise forget. Without a schema we ask for any JSON.
    """
    default_url, default_model = get_settings()
    base_url = base_url or default_url
    model = model or default_model

    body = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "format": schema or "json",
        "options": {"temperature": 0},
    }

    try:
        payload = _post(base_url, model, body)
    except LLMError as exc:
        # An older Ollama rejects a schema with HTTP 400. Retry once asking for plain JSON.
        if schema is None or getattr(exc, "status", None) != 400:
            raise
        body["format"] = "json"
        payload = _post(base_url, model, body)

    text = payload.get("response", "").strip()
    if not text:
        raise LLMError(f"Model '{model}' returned an empty response")
    return text


if __name__ == "__main__":
    base_url, model = get_settings()
    print(f"Server: {base_url}")
    print(f"Model:  {model}\n")
    reply = generate('Reply as JSON with one key: {"word": "ready"}')
    print(f"Model replied: {reply}")
