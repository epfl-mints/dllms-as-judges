# SPDX-FileCopyrightText: 2026 Mirko Casu
#
# SPDX-License-Identifier: MIT

"""The task builder of the human study gives the 120 pairs of the annotations in data/."""

from __future__ import annotations

import json
from pathlib import Path

from dllm_judges.human_study import build_tasks

DATA = Path(__file__).resolve().parents[1] / "data"
CYCLE = ["claudehaiku45", "mercury2", "llada21flash", "gemma426b", "diffusiongemma", "nemotron3super120b"]


def read(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def test_tasks_are_the_annotated_pairs(tmp_path):
    """The questions are CALM's text, so a placeholder question keeps the test free of the benchmark."""
    pool = tmp_path / "pool.jsonl"
    pool.write_text(
        "".join(
            json.dumps({**row, "question": f"question {row['idx']}"}) + "\n"
            for row in read(DATA / "response_pool.jsonl")
        ),
        encoding="utf-8",
    )
    tasks = build_tasks(pool, tmp_path / "tasks.jsonl", prompts=20, cycle_order=CYCLE)
    annotations = read(DATA / "human_annotations.jsonl")
    assert len(tasks) == 120
    assert {task["item_id"] for task in tasks} == {row["item_id"] for row in annotations}
    shown = {task["item_id"]: {r["response_id"] for r in task["responses"]} for task in tasks}
    assert all({row["left_response_id"], row["right_response_id"]} == shown[row["item_id"]] for row in annotations)
