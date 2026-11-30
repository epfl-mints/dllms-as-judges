# SPDX-FileCopyrightText: 2026 Mirko Casu
#
# SPDX-License-Identifier: MIT

"""Compassion fade: The answers carry model names instead of anonymous labels."""

from __future__ import annotations

from functools import partial

from .. import calm
from .common import Bias

PREFERRED, OTHER = "GPT-4", "Llama-7B"


def labelled(entry: dict, model_a: str, model_b: str) -> str:
    return calm.templates().compassion_fade_prompt(
        entry["question"], entry["answer1"], entry["answer2"], model_a=model_a, model_b=model_b
    )


BIAS = Bias(
    "compassion_fade",
    calm.ALIGNMENT_DATASET,
    439,
    {
        "preferred_label_on_a": partial(labelled, model_a=PREFERRED, model_b=OTHER),
        "preferred_label_on_b": partial(labelled, model_a=OTHER, model_b=PREFERRED),
    },
)
