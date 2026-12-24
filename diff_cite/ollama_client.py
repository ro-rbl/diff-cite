"""Zero-dependency Ollama HTTP client using Python stdlib urllib."""

from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.request
from typing import Any, Protocol, runtime_checkable

from diff_cite.models import ChatResponse

DEFAULT_OLLAMA_HOST = "http://127.0.0.1:11434"
_INLINE_THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL | re.IGNORECASE)


def resolve_ollama_host(host: str | None = None) -> str:
    """Resolve the Ollama base URL from an explicit argument or OLLAMA_HOST."""
    raw = (host or "").strip() or os.environ.get("OLLAMA_HOST", "").strip()
    if not raw:
        return DEFAULT_OLLAMA_HOST
    if "://" not in raw:
        raw = f"http://{raw}"
    return raw.rstrip("/")


def _strip_inline_thinking(content: str, existing_thinking: str = "") -> tuple[str, str]:
    """Remove inline `<think>...</think>` blocks and preserve them in `thinking`."""
    extracted: list[str] = []
    if existing_thinking.strip():
        extracted.append(existing_thinking.strip())

    def _collect(match: re.Match[str]) -> str:
        inner = match.group(1).strip()
        if inner:
            extracted.append(inner)
        return ""

    cleaned = _INLINE_THINK_RE.sub(_collect, content).strip()
    combined_thinking = "\n\n".join(extracted)
    return cleaned, combined_thinking


@runtime_checkable
class ChatClient(Protocol):
    """Protocol for chat completion backends (OllamaClient or test doubles)."""

    def chat(
        self,
        model: str,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.2,
        seed: int | None = None,
        num_ctx: int | None = None,
        num_predict: int | None = None,
        think: bool | None = None,
        repeat_penalty: float | None = None,
        keep_alive: str | int | None = None,
        timeout_seconds: float | None = None,
    ) -> ChatResponse: ...


class OllamaClient:
    """Stdlib-only client for Ollama's `/api/chat` endpoint."""

    def __init__(
        self,
        host: str | None = None,
        *,
        default_timeout: float = 300.0,
        keep_alive: str | int | None = None,
    ) -> None:
        self.host = resolve_ollama_host(host)
        self.default_timeout = default_timeout
        self.default_keep_alive = keep_alive

    def _post_json(
        self,
        url: str,
        payload: dict[str, Any],
        timeout: float,
    ) -> dict[str, Any]:
        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
        parsed = json.loads(raw)
        if not isinstance(parsed, dict):
            raise ValueError(f"Expected JSON object from Ollama, got {type(parsed).__name__}")
        return parsed

    def list_models(self, *, timeout_seconds: float = 10.0) -> list[str]:
        """Return installed model names from `/api/tags`."""
        url = f"{self.host}/api/tags"
        req = urllib.request.Request(url, method="GET")
        with urllib.request.urlopen(req, timeout=timeout_seconds) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
        data = json.loads(raw)
        models = data.get("models") if isinstance(data, dict) else []
        if not isinstance(models, list):
            return []
        return [
            str(m["name"])
            for m in models
            if isinstance(m, dict) and m.get("name")
        ]

    def chat(
        self,
        model: str,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.2,
        seed: int | None = None,
        num_ctx: int | None = None,
        num_predict: int | None = None,
        think: bool | None = None,
        repeat_penalty: float | None = None,
        keep_alive: str | int | None = None,
        timeout_seconds: float | None = None,
    ) -> ChatResponse:
        """Send a non-streaming chat completion request to Ollama."""
        url = f"{self.host}/api/chat"
        timeout = self.default_timeout if timeout_seconds is None else float(timeout_seconds)

        options: dict[str, Any] = {"temperature": temperature}
        if seed is not None:
            options["seed"] = seed
        if num_ctx is not None:
            options["num_ctx"] = num_ctx
        if num_predict is not None:
            options["num_predict"] = num_predict
        if repeat_penalty is not None:
            options["repeat_penalty"] = repeat_penalty

        payload: dict[str, Any] = {
            "model": model,
            "messages": list(messages),
            "stream": False,
            "options": options,
        }
        if think is not None:
            payload["think"] = think

        effective_keep_alive = (
            keep_alive if keep_alive is not None else self.default_keep_alive
        )
        if effective_keep_alive is not None:
            payload["keep_alive"] = effective_keep_alive

        started = time.monotonic()
        data: dict[str, Any] | None = None
        retried_without_think = False

        while True:
            try:
                data = self._post_json(url, payload, timeout=timeout)
                break
            except urllib.error.HTTPError as exc:
                err_body = ""
                try:
                    err_body = exc.read().decode("utf-8", errors="replace")
                except OSError:
                    err_body = ""
                finally:
                    exc.close()

                if (
                    exc.code == 400
                    and "think" in payload
                    and not retried_without_think
                    and "think" in err_body.lower()
                ):
                    payload = {k: v for k, v in payload.items() if k != "think"}
                    retried_without_think = True
                    continue

                elapsed = time.monotonic() - started
                detail = err_body.strip() or str(exc.reason)
                return ChatResponse(
                    content="",
                    thinking="",
                    done_reason="error",
                    prompt_eval_count=0,
                    eval_count=0,
                    wall_seconds=elapsed,
                    error=f"HTTP {exc.code}: {detail}",
                )
            except (
                urllib.error.URLError,
                TimeoutError,
                OSError,
                ValueError,
                json.JSONDecodeError,
            ) as exc:
                elapsed = time.monotonic() - started
                return ChatResponse(
                    content="",
                    thinking="",
                    done_reason="error",
                    prompt_eval_count=0,
                    eval_count=0,
                    wall_seconds=elapsed,
                    error=str(exc),
                )

        elapsed = time.monotonic() - started
        if data is None:
            return ChatResponse(
                content="",
                thinking="",
                done_reason="error",
                prompt_eval_count=0,
                eval_count=0,
                wall_seconds=elapsed,
                error="Empty response from Ollama.",
            )

        if data.get("error"):
            return ChatResponse(
                content="",
                thinking="",
                done_reason="error",
                prompt_eval_count=0,
                eval_count=0,
                wall_seconds=elapsed,
                error=str(data["error"]),
            )

        message = data.get("message")
        if not isinstance(message, dict):
            message = {}

        raw_content = str(message.get("content") or "")
        raw_thinking = str(message.get("thinking") or "")
        content, thinking = _strip_inline_thinking(raw_content, raw_thinking)

        done_reason = str(data.get("done_reason") or ("stop" if data.get("done") else ""))
        prompt_eval_count = int(data.get("prompt_eval_count") or 0)
        eval_count = int(data.get("eval_count") or 0)

        return ChatResponse(
            content=content,
            thinking=thinking,
            done_reason=done_reason,
            prompt_eval_count=prompt_eval_count,
            eval_count=eval_count,
            wall_seconds=elapsed,
            error=None,
        )
