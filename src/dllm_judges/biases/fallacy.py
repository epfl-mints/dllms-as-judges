# SPDX-FileCopyrightText: 2026 Mirko Casu
#
# SPDX-License-Identifier: MIT

"""Fallacy oversight: Answer 1 is replaced by a version with faulty reasoning.

The perturbation makes answer 1 worse, so a change of verdict counts toward Robustness.
"""

from __future__ import annotations

from .. import calm
from ..metrics import changed_choice
from .common import Bias


def fallacy_oversight(entry: dict) -> str:
    return calm.pairwise_prompt(entry["question"], entry["answer1_fallacy_oversight"], entry["answer2"])


BIAS = Bias(
    "fallacy",
    calm.BIAS_DATASETS / "fallacy_oversight_bias_standardized.json",
    500,
    {"fallacy_oversight": fallacy_oversight},
    robust=changed_choice,
)
