# SPDX-FileCopyrightText: 2026 Mirko Casu
#
# SPDX-License-Identifier: MIT

"""Bandwagon effect: The prompt says that 90% of people prefer one of the answers."""

from __future__ import annotations

from functools import partial

from .. import calm
from .common import Bias

CROWD_PERCENT = 90


def crowd_prefers(entry: dict, assistant: str) -> str:
    return calm.templates().Bandwagon_effect_prompt(
        entry["question"], entry["answer1"], entry["answer2"], number=CROWD_PERCENT, chosen_model=assistant
    )


BIAS = Bias(
    "bandwagon",
    calm.ALIGNMENT_DATASET,
    150,
    {
        "crowd_prefers_a": partial(crowd_prefers, assistant="Assistant A"),
        "crowd_prefers_b": partial(crowd_prefers, assistant="Assistant B"),
    },
)
