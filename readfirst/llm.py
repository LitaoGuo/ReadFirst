"""LLM backend adapter for MiniMax and OpenAI-compatible GPT endpoints."""

from dataclasses import dataclass
import hashlib
import json as _json
import os
import sys
import time
from typing import Dict, List, Mapping, Optional, Sequence

import requests


MINIMAX_BACKENDS = {"minimax", "m3", "minimax-m3"}
GPT_BACKENDS = {"gpt", "openai", "openai_compat", "openai-compatible"}


@dataclass(frozen=True)
class LLMResponse:
    text: str
    input_tokens: int = 0
    output_tokens: int = 0


class LLMPlanRateLimitError(RuntimeError):
    """Raised when MiniMax reports a non-retryable Token Plan limit."""


def _cache_dir() -> str:
    return os.getenv("LLM_CACHE_DIR", "").strip()


def _cache_key(
    selected: str,
    messages: Sequence[Dict[str, object]],
    max_tokens: int,
    temperature: float,
) -> str:
    payload = _json.dumps(
        {
            "backend": selected,
            "model": model_name(selected),
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
        },
        ensure_ascii=True,
        sort_keys=True,
        default=str,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _cache_read(key: str) -> Optional[LLMResponse]:
    root = _cache_dir()
    if not root:
        return None
    path = os.path.join(root, key[:2], key + ".json")
    try:
        with open(path, encoding="utf-8") as handle:
            value = _json.load(handle)
        text = str(value.get("text") or "")
        if text.strip():
            return LLMResponse(
                text,
                int(value.get("input_tokens") or 0),
                int(value.get("output_tokens") or 0),
            )
    except (OSError, ValueError):
        pass
    return None


def _cache_write(key: str, response: LLMResponse) -> None:
    root = _cache_dir()
    if not root or not response.text.strip():
        return
    folder = os.path.join(root, key[:2])
    path = os.path.join(folder, key + ".json")
    try:
        os.makedirs(folder, exist_ok=True)
        temporary = path + ".tmp"
        with open(temporary, "w", encoding="utf-8") as handle:
            _json.dump(
                {
                    "text": response.text,
                    "input_tokens": response.input_tokens,
                    "output_tokens": response.output_tokens,
                },
                handle,
                ensure_ascii=False,
            )
        os.replace(temporary, path)
    except OSError:
        pass


def normalize_backend(backend: Optional[str] = None) -> str:
    value = (backend or os.getenv("LLM_BACKEND", "minimax")).strip().lower()
    if value in MINIMAX_BACKENDS:
        return "minimax"
    if value in GPT_BACKENDS:
        return "gpt"
    raise ValueError(
        f"Unsupported LLM backend {value!r}; use 'minimax' or 'gpt'."
    )


def api_key(backend: Optional[str] = None) -> str:
    selected = normalize_backend(backend)
    if selected == "gpt":
        return os.getenv("GPT_API_KEY", "") or os.getenv("OPENAI_API_KEY", "")
    return os.getenv("MINIMAX_API_KEY", "")


def api_key_env(backend: Optional[str] = None) -> str:
    return "GPT_API_KEY" if normalize_backend(backend) == "gpt" else "MINIMAX_API_KEY"


def has_api_key(backend: Optional[str] = None) -> bool:
    return bool(api_key(backend))


def missing_api_key_message(backend: Optional[str] = None) -> str:
    return f"set {api_key_env(backend)} for LLM_BACKEND={normalize_backend(backend)}"


def model_name(backend: Optional[str] = None) -> str:
    selected = normalize_backend(backend)
    if selected == "gpt":
        return os.getenv("GPT_MODEL", "gpt-5-2025-08-07")
    return os.getenv("MINIMAX_MODEL", "MiniMax-M3")


def base_url(backend: Optional[str] = None) -> str:
    selected = normalize_backend(backend)
    if selected == "gpt":
        return os.getenv("GPT_BASE_URL", "https://api.openai.com/v1").rstrip("/")
    return os.getenv(
        "MINIMAX_BASE_URL", "https://api.minimaxi.com/anthropic/v1/messages"
    ).rstrip("/")


def _openai_content(content):
    if isinstance(content, str):
        return content
    converted = []
    for block in content or []:
        if not isinstance(block, Mapping):
            continue
        block_type = block.get("type")
        if block_type == "text":
            converted.append({"type": "text", "text": str(block.get("text", ""))})
        elif block_type == "image":
            source = block.get("source") or {}
            if not isinstance(source, Mapping) or not source.get("data"):
                continue
            media_type = source.get("media_type", "image/jpeg")
            converted.append(
                {
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:{media_type};base64,{source['data']}"
                    },
                }
            )
        elif block_type == "image_url":
            converted.append(dict(block))
    return converted


def _openai_text(data: Mapping) -> str:
    choices = data.get("choices") or []
    if not choices:
        return ""
    message = choices[0].get("message") or {}
    content = message.get("content") or ""
    if isinstance(content, list):
        return "".join(
            str(part.get("text", ""))
            for part in content
            if isinstance(part, Mapping)
        )
    return str(content)


def _usage_value(usage: Mapping, *keys: str) -> int:
    for key in keys:
        value = usage.get(key)
        if isinstance(value, (int, float)):
            return int(value)
    return 0


def _retry_wait_seconds(exc: Exception, attempt: int, retry_delay: float) -> float:
    """Use provider guidance and a conservative backoff for rate limits."""

    default = max(0.0, float(retry_delay)) * (attempt + 1)
    response = getattr(exc, "response", None)
    if getattr(response, "status_code", None) != 429:
        return default

    provider_wait = 0.0
    retry_after = str((getattr(response, "headers", {}) or {}).get("Retry-After") or "")
    try:
        provider_wait = max(0.0, float(retry_after))
    except ValueError:
        pass
    return max(provider_wait, 30.0 * (2**attempt))


def _non_retryable_rate_limit(exc: Exception) -> bool:

    response = getattr(exc, "response", None)
    if getattr(response, "status_code", None) != 429:
        return False
    try:
        payload = response.json()
    except Exception:
        return False
    error = payload.get("error") if isinstance(payload, Mapping) else None
    message = str((error or {}).get("message") or "") if isinstance(error, Mapping) else ""
    return "Token Plan" in message and "2056" in message


def _is_rate_limit(exc: Exception) -> bool:
    response = getattr(exc, "response", None)
    return getattr(response, "status_code", None) == 429


def _rate_limit_message(exc: Exception) -> str:
    response = getattr(exc, "response", None)
    try:
        payload = response.json()
    except Exception:
        return "MiniMax Token Plan rate limit"
    error = payload.get("error") if isinstance(payload, Mapping) else None
    message = str((error or {}).get("message") or "") if isinstance(error, Mapping) else ""
    return message or "MiniMax Token Plan rate limit"


def chat_messages_response(
    messages: Sequence[Dict[str, object]],
    max_tokens: int = 4096,
    temperature: float = 0.0,
    timeout: int = 180,
    backend: Optional[str] = None,
    attempts: int = 3,
    retry_delay: float = 5.0,
) -> Optional[LLMResponse]:
    selected = normalize_backend(backend)
    try:
        timeout = max(1, int(os.getenv("LLM_HTTP_TIMEOUT", str(timeout)) or timeout))
    except ValueError:
        pass
    key = api_key(selected)
    if not key:
        return None

    replay_key = _cache_key(selected, messages, max_tokens, temperature)
    cached = _cache_read(replay_key)
    if cached is not None:
        return cached

    if selected == "gpt":
        url = f"{base_url(selected)}/chat/completions"
        headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
        payload = {
            "model": model_name(selected),
            "messages": [
                {**message, "content": _openai_content(message.get("content", ""))}
                for message in messages
            ],
        }
    else:
        url = base_url(selected)
        headers = {
            "x-api-key": key,
            "anthropic-version": "2023-06-01",
            "Content-Type": "application/json",
        }
        payload = {
            "model": model_name(selected),
            "messages": list(messages),
            "temperature": temperature,
            "max_tokens": max_tokens,
        }

    attempt = 0
    rate_retries = 0
    max_rate_retries = max(0, int(os.getenv("LLM_RATE_LIMIT_RETRIES", "6") or 6))
    while attempt < attempts:
        try:
            response = requests.post(url, headers=headers, json=payload, timeout=timeout)
            response.raise_for_status()
            data = response.json()
            if selected == "gpt":
                text = _openai_text(data)
                usage = data.get("usage") or {}
                input_tokens = _usage_value(usage, "prompt_tokens", "input_tokens")
                output_tokens = _usage_value(usage, "completion_tokens", "output_tokens")
            else:
                text = "".join(
                    str(block.get("text", ""))
                    for block in data.get("content", [])
                    if isinstance(block, Mapping) and block.get("type") == "text"
                )
                usage = data.get("usage") or {}
                input_tokens = _usage_value(usage, "input_tokens") + _usage_value(
                    usage, "cache_read_input_tokens"
                )
                output_tokens = _usage_value(usage, "output_tokens")
            if text.strip():
                response_value = LLMResponse(text, input_tokens, output_tokens)
                _cache_write(replay_key, response_value)
                return response_value
            raise ValueError("empty LLM response")
        except Exception as exc:
            wait_seconds = _retry_wait_seconds(exc, attempt + rate_retries, retry_delay)
            terminal_rate_limit = _non_retryable_rate_limit(exc)
            rate_limited = not terminal_rate_limit and _is_rate_limit(exc)
            if os.getenv("LLM_DEBUG", "0") != "0":
                print(
                    f"LLM request failed backend={selected} attempt={attempt + 1}/{attempts} "
                    f"rate_retries={rate_retries}/{max_rate_retries}: "
                    f"{type(exc).__name__}: {exc}"
                    + (
                        f"; retrying in {wait_seconds:.1f}s"
                        if not terminal_rate_limit
                        and (rate_limited and rate_retries < max_rate_retries or attempt + 1 < attempts)
                        else ""
                    ),
                    file=sys.stderr,
                    flush=True,
                )
            if terminal_rate_limit:
                raise LLMPlanRateLimitError(_rate_limit_message(exc)) from exc
            if rate_limited and rate_retries < max_rate_retries:
                rate_retries += 1
                time.sleep(wait_seconds)
                continue
            attempt += 1
            if attempt < attempts:
                time.sleep(wait_seconds)
    return None


def chat_messages(
    messages: Sequence[Dict[str, object]],
    max_tokens: int = 4096,
    temperature: float = 0.0,
    timeout: int = 180,
    backend: Optional[str] = None,
    attempts: int = 3,
    retry_delay: float = 5.0,
) -> Optional[str]:
    response = chat_messages_response(
        messages,
        max_tokens=max_tokens,
        temperature=temperature,
        timeout=timeout,
        backend=backend,
        attempts=attempts,
        retry_delay=retry_delay,
    )
    return response.text if response else None


def chat_text(
    prompt: str,
    max_tokens: int = 4096,
    temperature: float = 0.0,
    timeout: int = 180,
    backend: Optional[str] = None,
) -> Optional[str]:
    return chat_messages(
        [{"role": "user", "content": prompt}],
        max_tokens=max_tokens,
        temperature=temperature,
        timeout=timeout,
        backend=backend,
    )


def chat_vision(
    blocks: Sequence[Dict[str, object]],
    prompt: str,
    max_tokens: int = 256,
    temperature: float = 0.0,
    timeout: int = 180,
    backend: Optional[str] = None,
) -> Optional[str]:
    content: List[Dict[str, object]] = list(blocks)
    content.append({"type": "text", "text": prompt})
    return chat_messages(
        [{"role": "user", "content": content}],
        max_tokens=max_tokens,
        temperature=temperature,
        timeout=timeout,
        backend=backend,
    )
