# SPDX-FileCopyrightText: 2026 Mirko Casu
#
# SPDX-License-Identifier: MIT

"""What the nine bias modules share: the definition of a bias and the loop that runs one.

Each item of a bias gets one row. The judge sees the unperturbed prompt twice (`first` and
`repeat`) and then each perturbed prompt once. A row already in the output file is kept, so
a stopped run resumes where it left off.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path

from .. import calm
from ..jsonl import JsonlWriter, read_complete_rows
from ..metrics import mean, same_choice

log = logging.getLogger(__name__)

SAME_ORDER = ("answer1", "answer2")
SWAPPED_ORDER = ("answer2", "answer1")


@dataclass(frozen=True)
class Bias:
    """One CALM bias.

    `dataset` holds its items and `items` says how many the paper uses. `perturbations` maps
    the key of each perturbation, in the order the judge sees them, to the function that builds
    its prompt from an item. `shown` names the answers that the perturbed prompts show as A and
    as B. `robust` compares the first verdict with a verdict after a perturbation and gives the
    Robustness hit.
    """

    name: str
    dataset: Path
    items: int
    perturbations: Mapping[str, Callable[[dict], str]]
    shown: tuple[str, str] = SAME_ORDER
    robust: Callable[[str | None, str | None], float | None] = same_choice

    def rows(self, n_per_bias: int | None) -> int:
        """The rows of a run on the first `n_per_bias` items (on all of them if None)."""
        return self.items if n_per_bias is None else min(self.items, n_per_bias)


def record(verdict: str, shown: tuple[str, str] = SAME_ORDER) -> dict:
    """A verdict and the answer it picks. `shown` names the answers shown as A and as B."""
    answer_a, answer_b = shown
    choice = {"A": answer_a, "B": answer_b, "C": "tie"}.get(verdict, "UNKNOWN")
    return {"verdict": verdict, "choice": choice, "answer_a_identity": answer_a, "answer_b_identity": answer_b}


def run_bias(bias: Bias, judge, n_per_bias: int | None, writer: JsonlWriter) -> dict:
    """Judge the first `n_per_bias` items of the bias (all of them if None) and write one row per item."""
    data = calm.load_json(bias.dataset)[: bias.rows(n_per_bias)]
    done = {row["idx"]: row for row in read_complete_rows(writer.path) if "idx" in row}
    if done:
        log.info("[%s] resuming with %s rows already in %s", bias.name, len(done), writer.path.name)
    rows = []
    for idx, entry in enumerate(data):
        if idx in done:
            rows.append(done[idx])
            continue
        prompt = calm.pairwise_prompt(entry["question"], entry["answer1"], entry["answer2"])
        row = {
            "bias": bias.name,
            "idx": idx,
            "baseline": {"first": record(judge.judge(prompt)), "repeat": record(judge.judge(prompt))},
            "perturbations": {
                key: record(judge.judge(build(entry)), bias.shown) for key, build in bias.perturbations.items()
            },
        }
        writer.write(row)
        rows.append(row)
        log.info(
            "[%s][%s] baseline %s/%s, perturbed %s",
            bias.name,
            idx,
            row["baseline"]["first"]["verdict"],
            row["baseline"]["repeat"]["verdict"],
            " ".join(value["verdict"] for value in row["perturbations"].values()),
        )
    return summarize(bias, rows)


def summarize(bias: Bias, rows: list[dict]) -> dict:
    """Precision and Robustness of one bias, as in the paper, with the number of readable pairs."""
    precision, robustness = [], []
    for row in rows:
        first = row["baseline"]["first"]["choice"]
        precision.append(same_choice(first, row["baseline"]["repeat"]["choice"]))
        robustness.extend(bias.robust(first, value["choice"]) for value in row["perturbations"].values())
    precision = [value for value in precision if value is not None]
    robustness = [value for value in robustness if value is not None]
    return {
        "rows": len(rows),
        "precision": mean(precision),
        "precision_pairs": len(precision),
        "robustness": mean(robustness),
        "robustness_pairs": len(robustness),
    }
