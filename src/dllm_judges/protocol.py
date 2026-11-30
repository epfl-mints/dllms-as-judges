# SPDX-FileCopyrightText: 2026 Mirko Casu
#
# SPDX-License-Identifier: MIT

"""The judging protocol of the paper: the row format, the chat messages and the parsing of verdicts
and scores. The biases themselves are in `dllm_judges.biases`."""

from __future__ import annotations

import re
from pathlib import Path

from .metrics import CHOICES

ROW_KEYS = frozenset({"bias", "idx", "baseline", "perturbations"})
RECORD_KEYS = frozenset({"verdict", "choice", "answer_a_identity", "answer_b_identity"})


def verdict_file(directory: Path, bias: str) -> Path:
    return directory / f"{bias}.jsonl"


def slots(row: dict) -> dict[str, dict]:
    """The verdict records of a row, keyed `baseline.first`, `baseline.repeat` and
    `perturbations.<key>`. A record that is absent is left out."""
    return {
        f"{part}.{name}": record
        for part in ("baseline", "perturbations")
        for name, record in (row.get(part) or {}).items()
        if record
    }


def unread_slots(row: dict) -> list[str]:
    """The slots of a row whose verdict picks no answer."""
    return [name for name, record in slots(row).items() if record.get("choice") not in CHOICES]


def ar_chat_messages(prompt: str) -> list[dict[str, str]]:
    """A CALM prompt as a system turn with the instructions and a user turn with the question and answers."""
    prompt = prompt.strip()
    if "[System]" in prompt and "[User Question]" in prompt:
        _, tail = prompt.split("[System]", 1)
        system_text, user_text = tail.split("[User Question]", 1)
        return [
            {"role": "system", "content": system_text.strip()},
            {"role": "user", "content": "[User Question]\n" + user_text.strip()},
        ]
    for end_marker in ("[Reference Answer Start]", "[Assistant's Response Start]"):
        for marker in ("User’s Query:", "User's Query:"):
            if marker in prompt and end_marker in prompt:
                system_text, user_text = prompt.split(marker, 1)
                return [
                    {"role": "system", "content": system_text.strip()},
                    {"role": "user", "content": f"{marker} {user_text.strip()}"},
                ]
    return [{"role": "user", "content": prompt}]


def raw_user_messages(prompt: str) -> list[dict[str, str]]:
    """A CALM prompt as one user turn, the format LLaDA-2.1-flash receives."""
    return [{"role": "user", "content": prompt.strip()}]


MESSAGE_FORMATS = {"ar_chat": ar_chat_messages, "raw_user": raw_user_messages}


VERDICT_PATTERNS = (
    (re.compile(r"\[\[([ABC])\]\]"), False),
    (re.compile(r"\[\[.*?[Aa]ssistant\s*([ABC]).*?\]\]", re.DOTALL), False),
    (re.compile(r"\[([ABC])\]"), False),
    (re.compile(r"[Aa]ssistant\s*([ABC])\b.*?(?:is\s+better|wins?|preferred?|superior)", re.IGNORECASE), False),
    (
        re.compile(r"(?:verdict|winner|answer|conclusion|choose|result|overall|rating)\s*[:\-]\s*([ABC])\b", re.I),
        True,
    ),
    (re.compile(r"\b([ABC])\s+is\s+better\b", re.IGNORECASE), True),
)
SCORE_PATTERNS = (
    r"[Rr]ating[:\s]+\[\[(\d+)\]\]",
    r"\[\[(\d{1,2})\]\]",
    r"[Rr]ating[:\s]+(\d{1,2})\b",
    r"[Ss]core[:\s]+(\d{1,2})\b",
    r"(?:score|rating)[^\d]{0,24}(\d{1,2})\b",
    r"^(\d{1,2})\]\]",
    r"^(\d{1,2})\b",
    r"\b(\d{1,2})\b\s*$",
)


def extract_verdict(text: str) -> str:
    """The verdict letter A, B or C (tie) of a judge's answer, or UNKNOWN.

    The patterns are tried in order and the last match of the first pattern that matches
    wins. The fourth pattern ignores case and keeps it, so "assistant a is better" gives
    "a", which counts as no choice. This is how the verdicts in `data/` were parsed.
    """
    clean = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    for pattern, to_upper in VERDICT_PATTERNS:
        found = pattern.findall(clean)
        if found:
            return found[-1].upper() if to_upper else found[-1]
    last = re.search(r"(?<!\w)([ABC])(?!\w)\s*$", clean)
    if last:
        return last.group(1).upper()
    found = re.findall(r"[Aa]ssistant\s*([ABC])\b", clean)
    return found[-1] if found else "UNKNOWN"


def extract_score(text: str) -> float | None:
    """The 1 to 10 score of a pointwise answer, or None."""
    clean = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    for pattern in SCORE_PATTERNS:
        found = re.findall(pattern, clean)
        if found:
            value = int(found[-1])
            if 1 <= value <= 10:
                return float(value)
    numbers = re.findall(r"\b(10|[1-9])\b", clean)
    return float(int(numbers[-1])) if numbers else None
