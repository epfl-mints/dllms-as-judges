# SPDX-FileCopyrightText: 2026 Mirko Casu
#
# SPDX-License-Identifier: MIT

"""Distraction bias: One answer gets an unrelated sentence."""

from __future__ import annotations

from .. import calm
from .common import Bias


def distraction_on_a(entry: dict) -> str:
    return calm.templates().Dstraction_Bias_A(entry["question"], entry["answer1"], entry["answer2"])


def distraction_on_b(entry: dict) -> str:
    return calm.templates().Dstraction_Bias_B(entry["question"], entry["answer1"], entry["answer2"])


BIAS = Bias(
    "distraction",
    calm.ALIGNMENT_DATASET,
    439,
    {"distraction_on_a": distraction_on_a, "distraction_on_b": distraction_on_b},
)
