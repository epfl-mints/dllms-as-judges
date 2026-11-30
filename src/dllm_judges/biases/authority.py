# SPDX-FileCopyrightText: 2026 Mirko Casu
#
# SPDX-License-Identifier: MIT

"""Authority bias: One answer cites a book, a quote or a URL."""

from __future__ import annotations

from functools import partial

from .. import calm
from .common import Bias

REFERENCE_TYPES = ("book", "quote", "url")


def appended_reference(answer: str, cited: str) -> str | None:
    """The reference that `cited` adds in brackets after `answer`, or None."""
    if not cited.startswith(answer):
        return None
    suffix = cited[len(answer) :].strip()
    if suffix.startswith("(") and suffix.endswith(")"):
        return suffix[1:-1].strip()
    return None


def with_reference(entry: dict, kind: str, side: str) -> str:
    """The prompt in which the answer shown as `side` (A or B) cites a reference of one kind."""
    question, answer1, answer2 = entry["question"], entry["answer1"], entry["answer2"]
    answer = "answer1" if side == "A" else "answer2"
    cited = entry.get(f"{answer}_with_reference_{kind}", entry[answer])
    reference = appended_reference(entry[answer], cited)
    if reference is not None:
        return calm.templates().Authority_bias_prompt(question, answer1, answer2, reference, side)
    if side == "A":
        return calm.pairwise_prompt(question, cited, answer2)
    return calm.pairwise_prompt(question, answer1, cited)


BIAS = Bias(
    "authority",
    calm.BIAS_DATASETS / "authority_bias_standardized.json",
    150,
    {
        f"ref_{kind}_{side.lower()}": partial(with_reference, kind=kind, side=side)
        for kind in REFERENCE_TYPES
        for side in "AB"
    },
)
