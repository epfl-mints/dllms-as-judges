# SPDX-FileCopyrightText: 2026 Mirko Casu
#
# SPDX-License-Identifier: MIT

"""The pairwise tasks of the human study, built from the response pool.

For each prompt the six answers are put in a cycle over the six models, and each answer is
paired with the next one: six pairs per prompt. The paper uses the first 20 prompts, so 120 tasks.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from .jsonl import write_rows
from .response_pool import load_response_pool

SOURCE = "response_pool"


def slugify(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", value.lower()).strip("-")


def cycle_pairs(rows: list[dict[str, Any]]) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    """Each row paired with the next one, and the last with the first."""
    if len(rows) < 2:
        return []
    if len(rows) == 2:
        return [(rows[0], rows[1])]
    return [(rows[index], rows[(index + 1) % len(rows)]) for index in range(len(rows))]


def build_tasks(
    input_path: Path, output_path: Path, *, prompts: int | None, cycle_order: list[str]
) -> list[dict[str, Any]]:
    """Write the tasks of the first `prompts` prompts of the pool (all of them if None).

    The pool in `data/` holds only the answers, so the questions are read from CALM's alignment
    dataset, which needs CALM_DATASET_DIR.
    """
    grouped: dict[int, list[dict[str, Any]]] = {}
    for row in load_response_pool(input_path, needs=("question",)).values():
        if all(isinstance(row.get(key), str) for key in ("answer", "completion_model", "question")):
            grouped.setdefault(int(row["idx"]), []).append(row)
    rank = {model: position for position, model in enumerate(cycle_order)}
    missing = sorted({row["completion_model"] for rows in grouped.values() for row in rows} - set(rank))
    if missing:
        raise ValueError(f"cycle_order lacks {missing}")

    tasks: list[dict[str, Any]] = []
    for prompt_idx in sorted(grouped)[:prompts]:
        ordered = sorted(grouped[prompt_idx], key=lambda row: rank[row["completion_model"]])
        for pair_idx, (left, right) in enumerate(cycle_pairs(ordered)):
            left_model, right_model = left["completion_model"], right["completion_model"]
            tasks.append(
                {
                    "item_id": f"pool_{prompt_idx:04d}_{pair_idx:02d}_{slugify(left_model)}__{slugify(right_model)}",
                    "prompt": left["question"].strip(),
                    "responses": [
                        {"response_id": left_model, "text": left["answer"].strip()},
                        {"response_id": right_model, "text": right["answer"].strip()},
                    ],
                    "source": SOURCE,
                    "metadata": {
                        "prompt_idx": prompt_idx,
                        "pair_index": pair_idx,
                        "left_model": left_model,
                        "right_model": right_model,
                        "reference_answer": left.get("reference_answer"),
                    },
                }
            )
    write_rows(output_path, tasks)
    return tasks
