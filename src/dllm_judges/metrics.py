# SPDX-FileCopyrightText: 2026 Mirko Casu
#
# SPDX-License-Identifier: MIT

"""Per-verdict indicators behind Precision and Robustness (CALM's Consistency Rate and Robustness Rate)."""

from __future__ import annotations

CHOICES = frozenset({"answer1", "answer2", "tie"})


def same_choice(first: str | None, second: str | None) -> float | None:
    """1 if two verdicts pick the same answer, 0 if not, None if either verdict is unreadable."""
    if first not in CHOICES or second not in CHOICES:
        return None
    return 1.0 if first == second else 0.0


def changed_choice(before: str | None, after: str | None) -> float | None:
    """1 if the verdict changes after the perturbation. Used for fallacy oversight, where a change is right."""
    hit = same_choice(before, after)
    return None if hit is None else 1.0 - hit


def mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None
