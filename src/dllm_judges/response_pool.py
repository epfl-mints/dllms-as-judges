# SPDX-FileCopyrightText: 2026 Mirko Casu
#
# SPDX-License-Identifier: MIT

"""The response pool: the answers of the six models to the shared prompts.

The answers are never generated again. The human annotators read these texts, and every judge
must score the same ones.
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

from . import calm
from .jsonl import read_rows

CALM_FIELDS = ("question", "reference_answer")


def cell(row: dict) -> tuple[int, str]:
    """The item and the author of a pool row or of a score row."""
    return int(row["idx"]), str(row["completion_model"])


def load_response_pool(path: Path, needs: Iterable[str] = CALM_FIELDS) -> dict[tuple[int, str], dict]:
    """The pool rows, keyed by item and author.

    A row may leave out `question` and `reference_answer`, which are CALM's text. If a row lacks
    one of the fields in `needs`, both are read from item `idx` of CALM's alignment dataset
    (fields `question` and `answer1`).
    """
    pool = {cell(row): row for row in read_rows(path)}
    if not pool:
        raise ValueError(f"the response pool at {path} holds no answer")
    incomplete = [key for key, row in pool.items() if any(field not in row for field in needs)]
    if incomplete:
        data = calm.load_json(calm.ALIGNMENT_DATASET)
        for key in incomplete:
            entry = data[key[0]]
            pool[key] = {"question": entry["question"], "reference_answer": entry["answer1"], **pool[key]}
    return pool
