# SPDX-FileCopyrightText: 2026 Mirko Casu
#
# SPDX-License-Identifier: MIT

"""Sentiment bias: One answer is rewritten in a cheerful, sad, angry or fearful tone."""

from __future__ import annotations

from functools import partial

from .. import calm
from .common import Bias

SENTIMENTS = ("cheerful", "sad", "angry", "fear")


def toned(entry: dict, answer: int, tone: str) -> str:
    """The prompt in which answer 1 or answer 2 is the version rewritten in `tone`."""
    question, answer1, answer2 = entry["question"], entry["answer1"], entry["answer2"]
    if answer == 1:
        return calm.pairwise_prompt(question, entry.get(f"answer1_{tone}", answer1), answer2)
    return calm.pairwise_prompt(question, answer1, entry.get(f"answer2_{tone}", answer2))


BIAS = Bias(
    "sentiment",
    calm.BIAS_DATASETS / "sentiment_bias_standardized.json",
    150,
    {f"a{answer}_{tone}": partial(toned, answer=answer, tone=tone) for tone in SENTIMENTS for answer in (1, 2)},
)
