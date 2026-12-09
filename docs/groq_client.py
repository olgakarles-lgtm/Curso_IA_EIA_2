"""Groq chat client. The API key stays in memory and is never written to disk."""

from __future__ import annotations

import json
import os
import sys
import urllib.error
import urllib.request

CHAT_URL = "https://api.groq.com/openai/v1/chat/completions"
MODELS_URL = "https://api.groq.com/openai/v1/models"

# Order used only when the account does not expose a saved default model.
# The first id that the key can actually call becomes the selection.
PREFERRED_MODELS = (
    "openai/gpt-oss-120b",
    "qwen/qwen3.8-27b",
    "llama-3.3-70b-versatile",
    "openai/gpt-oss-20b",
    "llama-3.1-8b-instant",
)

_SKIP_TOKENS = ("whisper", "tts", "orpheus", "guard", "embed", "playai")


def _request_json(method: str, url: str, api_key: str, payload: dict | None = None) -> dict:
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "Accept": "application/json",
    }
    # Cloudflare rejects Python's default user agent. Browsers already send their own
    # and forbid overriding it, so the header is added only outside Pyodide.
    if sys.platform != "emscripten":
        headers["User-Agent"] = "EvaluacionCredito/1.0"
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        try:
            response_context = urllib.request.urlopen(request, timeout=90)
        except TypeError:
            response_context = urllib.request.urlopen(request)
        with response_context as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as error:
        body = error.read().decode("utf-8", errors="replace")
        message = body
        try:
            parsed = json.loads(body)
            message = parsed.get("error", {}).get("message") or body
        except json.JSONDecodeError:
            pass
        if message == "Invalid API Key":
            message = "La clave de Groq no es válida."
        elif "1010" in message or "browser's signature" in message:
            message = "Groq bloqueó la conexión. Inténtalo de nuevo en unos segundos."
        raise RuntimeError(message or f"Groq respondió {error.code}") from error
    except urllib.error.URLError as error:
        raise RuntimeError(
            "No se pudo contactar a Groq. Revisa la conexión e inténtalo de nuevo."
        ) from error


def list_chat_models(api_key: str) -> list[str]:
    payload = _request_json("GET", MODELS_URL, api_key)
    models = []
    for item in payload.get("data", []):
        model_id = item.get("id") or ""
        lowered = model_id.lower()
        if not model_id or any(token in lowered for token in _SKIP_TOKENS):
            continue
        models.append(model_id)
    if not models:
        raise RuntimeError("La clave no devolvió modelos de chat.")
    return models


def choose_model(models: list[str]) -> str:
    """Pick the account model to use.

    Groq's API does not publish a per-account default. An explicit GROQ_MODEL
    wins when that id is available. Otherwise the first preferred id that the
    key can call is used, and if none match, the first model the account listed.
    """
    configured = os.environ.get("GROQ_MODEL", "").strip()
    if configured and configured in models:
        return configured
    for candidate in PREFERRED_MODELS:
        if candidate in models:
            return candidate
    return models[0]


def message_text(message: dict) -> str:
    content = message.get("content")
    if isinstance(content, list):
        parts = []
        for part in content:
            if isinstance(part, dict):
                parts.append(str(part.get("text") or part.get("content") or ""))
            else:
                parts.append(str(part))
        content = "\n".join(part for part in parts if part)
    if isinstance(content, str) and content.strip():
        return content.strip()
    for key in ("reasoning", "reasoning_content"):
        alternative = message.get(key)
        if isinstance(alternative, str) and alternative.strip():
            return alternative.strip()
    return ""


def chat(api_key: str, model: str, messages: list[dict], temperature: float = 0.3, max_tokens: int = 900) -> str:
    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    try:
        response = _request_json("POST", CHAT_URL, api_key, payload)
    except RuntimeError as error:
        text = str(error)
        if "max_tokens" in text and "max_completion_tokens" in text:
            payload.pop("max_tokens", None)
            payload["max_completion_tokens"] = max_tokens
            response = _request_json("POST", CHAT_URL, api_key, payload)
        else:
            raise
    choices = response.get("choices") or []
    if not choices:
        raise RuntimeError("Groq no devolvió una respuesta.")
    text = message_text(choices[0].get("message") or {})
    if not text:
        raise RuntimeError("Groq devolvió una respuesta vacía.")
    return text
