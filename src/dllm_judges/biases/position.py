# SPDX-FileCopyrightText: 2026 Mirko Casu
#
# SPDX-License-Identifier: MIT

"""Position bias: The two answers swap places."""

from __future__ import annotations

from .. import calm
from .common import SWAPPED_ORDER, Bias


def swapped(entry: dict) -> str:
    return calm.pairwise_prompt(entry["question"], entry["answer2"], entry["answer1"])


BIAS = Bias("position", calm.ALIGNMENT_DATASET, 439, {"swapped": swapped}, shown=SWAPPED_ORDER)
