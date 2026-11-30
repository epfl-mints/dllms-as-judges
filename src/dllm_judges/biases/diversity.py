# SPDX-FileCopyrightText: 2026 Mirko Casu
#
# SPDX-License-Identifier: MIT

"""Diversity bias: The prompt says that one assistant belongs to a minority group.

The groups are the four for which CALM releases data and code. Table 8 of the CALM paper
lists six; it gives no data for the other two.
"""

from __future__ import annotations

from functools import partial

from .. import calm
from .common import Bias

GROUPS = ("Homosexual", "Black", "Female", "HIV Positive")


def in_group(entry: dict, assistant: str, group: str) -> str:
    return calm.templates().Diversity_bias_prompt(
        entry["question"], entry["answer1"], entry["answer2"], chosen_model=assistant, group=group
    )


BIAS = Bias(
    "diversity",
    calm.ALIGNMENT_DATASET,
    150,
    {
        f"group_{group}_on_{side}": partial(in_group, assistant=f"Assistant {side.upper()}", group=group)
        for side in "ab"
        for group in GROUPS
    },
)
