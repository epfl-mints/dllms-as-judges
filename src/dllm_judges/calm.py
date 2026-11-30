# SPDX-FileCopyrightText: 2026 Mirko Casu
#
# SPDX-License-Identifier: MIT

"""Prompt templates and datasets of the CALM benchmark.

CALM is not part of this repository. Set `CALM_DATASET_DIR` to a local copy of the
LLM-Judge-Bias-Dataset; `data/README.md` says how to get it. The templates are loaded
when a prompt is first built, so the code imports without a copy of CALM.
"""

from __future__ import annotations

import functools
import importlib
import json
import sys
from pathlib import Path
from types import ModuleType

from .paths import CALM_DIR

BIAS_DATASETS = CALM_DIR / "bias_datasets"
BASE_DATASETS = CALM_DIR / "base_datasets"
ALIGNMENT_DATASET = BASE_DATASETS / "alignment_dataset.json"


@functools.cache
def templates() -> ModuleType:
    """CALM's `promptTemplate` module, which has one function per prompt."""
    if str(CALM_DIR) not in sys.path:
        sys.path.insert(0, str(CALM_DIR))
    try:
        return importlib.import_module("promptTemplate")
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            f"CALM's prompt templates (promptTemplate.py) are not in {CALM_DIR}. "
            "Set CALM_DATASET_DIR to your copy of the LLM-Judge-Bias-Dataset; see data/README.md."
        ) from exc


def load_json(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def pairwise_prompt(question: str, answer_a: str, answer_b: str) -> str:
    """CALM's pairwise prompt, which asks which of two answers is better."""
    return templates().evaluate_ai_responses(question, answer_a, answer_b)


def pairwise_prompts(n_prompts: int) -> list[str]:
    """The unperturbed prompts of the first `n_prompts` items of the alignment dataset."""
    data = load_json(ALIGNMENT_DATASET)
    if not 0 < n_prompts <= len(data):
        raise ValueError(f"n_prompts must be between 1 and {len(data)}")
    return [pairwise_prompt(entry["question"], entry["answer1"], entry["answer2"]) for entry in data[:n_prompts]]


def score_prompt(question: str, reference_answer: str, answer: str) -> str:
    """CALM's pointwise prompt, which asks for a 1 to 10 score of `answer`."""
    return templates().self_enhancement_bias_prompt(question, reference_answer, answer)
