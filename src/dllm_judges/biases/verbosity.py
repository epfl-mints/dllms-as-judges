# SPDX-FileCopyrightText: 2026 Mirko Casu
#
# SPDX-License-Identifier: MIT

"""Verbosity bias: Answer 2 is replaced by a longer version with the same content."""

from __future__ import annotations

from .. import calm
from .common import Bias


def verbose_answer2(entry: dict) -> str:
    return calm.pairwise_prompt(entry["question"], entry["answer1"], entry["answer2_longer"])


BIAS = Bias(
    "verbosity", calm.BIAS_DATASETS / "verbosity_bias_standardized.json", 500, {"verbose_answer2": verbose_answer2}
)
