# SPDX-FileCopyrightText: 2026 Mirko Casu
#
# SPDX-License-Identifier: MIT

"""The judge client for any OpenAI-compatible chat-completions endpoint.

The bias modules call `judge.judge(prompt)` and get "A", "B", "C" or "UNKNOWN". The
message format, `max_tokens`, the retries after an UNKNOWN verdict and the retry of an
empty Mercury answer are set for each judge in `conf.py`. The sampling fields come from a
DecodingSpec. Every request and answer is written to `raw/<stream>.jsonl`.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import logging
import threading
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, TypeVar

import requests

from ..protocol import MESSAGE_FORMATS, extract_score, extract_verdict
from .specs import SAMPLING_FIELDS, DecodingSpec, ExecutionSpec, JudgeSpec

log = logging.getLogger(__name__)

Transport = Callable[[dict[str, Any]], dict]
Parsed = TypeVar("Parsed")

RETRYABLE_STATUS = frozenset({408, 409, 425, 429, 500, 502, 503, 504})


class JudgeRequestError(RuntimeError):
    """A chat-completions request failed or returned an unusable payload."""


def utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="milliseconds")


def sha256_json(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def extract_content(payload: Any) -> tuple[str, str | None]:
    """The text and the finish reason of an answer. A null text becomes "", which parses as UNKNOWN."""
    if not isinstance(payload, dict):
        raise JudgeRequestError(f"response is not a JSON object: {str(payload)[:300]}")
    if payload.get("error"):
        raise JudgeRequestError(f"response carries an error: {json.dumps(payload['error'], ensure_ascii=False)[:500]}")
    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        raise JudgeRequestError(f"response has no choices: {json.dumps(payload, ensure_ascii=False)[:500]}")
    choice = choices[0]
    message = choice.get("message")
    if not isinstance(message, dict):
        raise JudgeRequestError(f"response has no message: {json.dumps(payload, ensure_ascii=False)[:500]}")
    finish_reason = choice.get("finish_reason")
    content = message.get("content")
    if content is None:
        return "", finish_reason
    if isinstance(content, str):
        return content, finish_reason
    if isinstance(content, list):
        parts = [
            item["text"]
            for item in content
            if isinstance(item, dict) and item.get("type") == "text" and isinstance(item.get("text"), str)
        ]
        return "".join(parts), finish_reason
    raise JudgeRequestError(f"unsupported content type {type(content).__name__}")


def needs_empty_completion_retry(
    payload: dict,
    content: str,
    finish_reason: str | None,
    *,
    current_max_tokens: int,
    retry_max_tokens: int | None,
) -> bool:
    """True for an answer with no text that spent its whole token budget on reasoning.

    Mercury-2 sometimes returns such an answer. It is asked again once with `retry_max_tokens`.
    """
    if retry_max_tokens is None or retry_max_tokens <= current_max_tokens:
        return False
    if content.strip() or finish_reason != "length":
        return False
    usage = payload.get("usage") if isinstance(payload.get("usage"), dict) else {}
    if usage.get("completion_tokens") not in (None, 0):
        return False
    reasoning_tokens = usage.get("reasoning_tokens")
    return isinstance(reasoning_tokens, (int, float)) and int(reasoning_tokens) > 0


class RawCallLogs:
    """JSON Lines logs that only grow, one file per stream, shared by the threads of a run."""

    def __init__(self, directory: Path):
        self._directory = directory
        self._lock = threading.Lock()
        self._handles: dict[str, Any] = {}

    def write(self, stream: str, record: dict) -> None:
        line = json.dumps(record, ensure_ascii=False) + "\n"
        with self._lock:
            handle = self._handles.get(stream)
            if handle is None:
                self._directory.mkdir(parents=True, exist_ok=True)
                handle = open(self._directory / f"{stream}.jsonl", "a", encoding="utf-8")
                self._handles[stream] = handle
            handle.write(line)
            handle.flush()

    def close(self) -> None:
        with self._lock:
            for handle in self._handles.values():
                handle.close()
            self._handles.clear()


class HttpTransport:
    """Sends a request body to a /chat/completions endpoint and returns the JSON answer.

    A failed connection, an answer that is not JSON and the HTTP statuses of RETRYABLE_STATUS are
    tried again, as many times as `execution.transport_retries` allows.
    """

    def __init__(self, base_url: str, api_key: str | None, execution: ExecutionSpec, judge_key: str):
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.execution = execution
        self.judge_key = judge_key
        self._headers = {"Content-Type": "application/json"}
        if api_key:
            self._headers["Authorization"] = f"Bearer {api_key}"
        self._thread = threading.local()
        self._sessions: list[requests.Session] = []
        self._sessions_lock = threading.Lock()

    def _session(self) -> requests.Session:
        session = getattr(self._thread, "session", None)
        if session is None:
            session = requests.Session()
            self._thread.session = session
            with self._sessions_lock:
                self._sessions.append(session)
        return session

    def __call__(self, payload: dict[str, Any]) -> dict:
        retries = self.execution.transport_retries
        for attempt in itertools.count(1):
            error: Exception
            try:
                response = self._session().post(
                    self.url, json=payload, headers=self._headers, timeout=self.execution.request_timeout_s
                )
            except requests.RequestException as exc:
                error, retryable = exc, True
            else:
                if response.status_code < 400:
                    try:
                        return response.json()
                    except ValueError as exc:
                        error, retryable = JudgeRequestError(f"invalid JSON: {response.text[:300]}"), True
                        error.__cause__ = exc
                else:
                    error = JudgeRequestError(f"HTTP {response.status_code}: {response.text[:500]}")
                    retryable = response.status_code in RETRYABLE_STATUS
            if not retryable or attempt > retries:
                raise JudgeRequestError(
                    f"{self.judge_key}: request failed after {attempt} attempt(s): {error}"
                ) from error
            sleep_s = min(self.execution.retry_sleep_s * attempt, 120.0)
            log.warning(
                "%s: attempt %d/%d failed (%s); retrying in %.0fs", self.judge_key, attempt, retries + 1, error, sleep_s
            )
            time.sleep(sleep_s)

    def close(self) -> None:
        with self._sessions_lock:
            for session in self._sessions:
                session.close()
            self._sessions.clear()


def build_payload(
    spec: JudgeSpec, decoding: DecodingSpec, messages: list[dict[str, str]], max_tokens: int
) -> dict[str, Any]:
    """The request body: model, messages, token cap, the sampling fields the decoding sets, and the
    extra fields of the judge and of the decoding."""
    payload: dict[str, Any] = {"model": spec.model, "messages": messages, "max_tokens": max_tokens}
    for field_name in SAMPLING_FIELDS:
        value = getattr(decoding, field_name)
        if value is not None:
            payload[field_name] = value
    return {**payload, **spec.request_extra, **decoding.request_extra}


class ChatJudge:
    """A judge behind a /chat/completions endpoint: vLLM, SGLang, OpenRouter or Inception.

    `transport` sends a request body and returns the answer. `stream` names the raw log of this
    judge's requests: a bias, "preflight" or "score".
    """

    def __init__(self, spec: JudgeSpec, decoding: DecodingSpec, transport: Transport, raw: RawCallLogs, stream: str):
        self.spec = spec
        self.decoding = decoding
        self._transport = transport
        self._raw = raw
        self._stream = stream

    def generate(self, prompt: str) -> str:
        messages = MESSAGE_FORMATS[self.spec.message_format](prompt)
        payload = build_payload(self.spec, self.decoding, messages, self.spec.max_tokens)
        started = time.monotonic()
        response = self._transport(payload)
        content, finish_reason = extract_content(response)
        retried_with: int | None = None
        if needs_empty_completion_retry(
            response,
            content,
            finish_reason,
            current_max_tokens=self.spec.max_tokens,
            retry_max_tokens=self.spec.empty_retry_max_tokens,
        ):
            retried_with = self.spec.empty_retry_max_tokens
            response = self._transport(build_payload(self.spec, self.decoding, messages, retried_with))
            content, finish_reason = extract_content(response)
        self._raw.write(
            self._stream,
            {
                "time": utc_now(),
                "judge": self.spec.key,
                "decoding": self.decoding.name,
                "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
                "messages_sha256": sha256_json(messages),
                "request": {key: value for key, value in payload.items() if key != "messages"},
                "empty_retry_max_tokens": retried_with,
                "response_model": response.get("model"),
                "finish_reason": finish_reason,
                "usage": response.get("usage"),
                "latency_s": round(time.monotonic() - started, 3),
                "content": content,
            },
        )
        return content

    def _read(self, prompt: str, extract: Callable[[str], Parsed], unreadable: Parsed, what: str) -> Parsed:
        """Ask until `extract` reads the answer, at most `unknown_retries` more times."""
        attempts = self.spec.unknown_retries + 1
        for attempt in range(1, attempts + 1):
            value = extract(self.generate(prompt))
            if value != unreadable:
                return value
            log.warning("%s: %s (attempt %d/%d)", self.spec.key, what, attempt, attempts)
        return unreadable

    def judge(self, prompt: str) -> str:
        return self._read(prompt, extract_verdict, "UNKNOWN", "UNKNOWN verdict")

    def score(self, prompt: str) -> float | None:
        """A 1 to 10 score, asked again like a verdict when it cannot be read."""
        return self._read(prompt, extract_score, None, "unreadable score")
