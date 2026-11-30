#!/usr/bin/env python3

# SPDX-FileCopyrightText: 2026 Mirko Casu
#
# SPDX-License-Identifier: MIT

"""The paradigm gap on Accuracy, and the three matched pairs.

1. The paradigm gap on Accuracy, with the statistic of the paper: the linearly weighted kappa
   against the reference of five annotators. The bootstrap resamples the 20 source prompts, with
   the same draw for the six judges. A TOST at alpha .05 finds the two paradigms equivalent for
   any margin above the larger absolute bound of the 90% interval.
2. Precision and Robustness of each matched pair, diffusion minus autoregressive, with the
   bootstrap over the item pools of `pool_structure.py`.

Both are numbers of the paper. `paper_numbers.py` takes the draws of part 1 from here, so the two
reports print the same intervals.

    python analysis/accuracy_and_pairs.py
"""

from __future__ import annotations

import numpy as np

import common
import human_agreement
import pool_structure


def accuracy_draws(rows: dict[str, list[dict]]) -> tuple[np.ndarray, np.ndarray]:
    """The weighted kappa of the six judges and its bootstrap over the source prompts, on a generator of
    its own. Every interval of a difference on Accuracy comes from these draws."""
    point, boot, _ = human_agreement.kappa_draws(rows, np.random.default_rng(common.SEED))
    return point, boot


def accuracy(L: list[str]) -> None:
    point, boot = accuracy_draws(human_agreement.accuracy_rows(common.load_scores()))
    d, a = common.DIFFUSION_ROWS, common.AR_ROWS
    gemma_d, gemma_a = common.GEMMA_PAIR
    i, k = common.JUDGES.index(gemma_d), common.JUDGES.index(gemma_a)

    L += [
        "## 1. The paradigm gap on Accuracy",
        "",
        "Linearly weighted kappa against the reference of five annotators. The bootstrap resamples the",
        f"20 source prompts ({common.B:,} resamples), with one draw for the six judges.",
        "",
        "| judge | kappa_w |",
        "|---|---|",
    ]
    L += [f"| {common.LABEL[j]} | {point[n]:.3f} |" for n, j in enumerate(common.JUDGES)]
    for name, value, draws in (
        (
            "diffusion - autoregressive (three against three)",
            point[d].mean() - point[a].mean(),
            boot[d].mean(axis=0) - boot[a].mean(axis=0),
        ),
        (f"{common.LABEL[gemma_d]} - {common.LABEL[gemma_a]}", point[i] - point[k], boot[i] - boot[k]),
    ):
        lo95, hi95 = np.percentile(draws, [2.5, 97.5])
        lo90, hi90 = np.percentile(draws, [5, 95])
        L += [
            "",
            f"**{name}**: {value:+.3f}, 95% CI [{lo95:+.3f}, {hi95:+.3f}], 90% CI [{lo90:+.3f}, {hi90:+.3f}].  ",
            f"Equivalence (TOST, alpha .05) holds only for a margin wider than {max(abs(lo90), abs(hi90)):.3f}; "
            f"at a margin of .05 it {'holds' if max(abs(lo90), abs(hi90)) < 0.05 else 'does not hold'}.",
        ]
    L.append("")


def pairs(L: list[str]) -> None:
    tables = pool_structure.indicator_tables(pool_structure.load_verdicts())
    full = pool_structure.all_items(tables)
    boot = pool_structure.resampled_items(tables, np.random.default_rng(common.SEED), pool_structure.B_MACRO)
    L += [
        "## 2. The three matched pairs, diffusion minus autoregressive",
        "",
        f"Mean over the nine biases. The bootstrap resamples the items of each pool together ({pool_structure.B_MACRO:,} resamples).",
        "",
        "This is the table of the gap by pair in the paper. The Robustness of an item is the mean over its",
        "perturbed verdicts. Section 2 of `paper_numbers.md` tests the same gaps with the resamples of",
        "Table 2, where each bias pools its verdicts, so a value there can differ in the third decimal.",
        "",
        "| pair | Precision (d / AR) | gap | 95% CI | Robustness (d / AR) | gap | 95% CI |",
        "|---|---|---|---|---|---|---|",
    ]
    for d, a in common.PAIRS:
        cells = []
        for metric in pool_structure.METRICS:
            pd_, pa = (pool_structure.judge_mean(tables, j, full, metric) for j in (d, a))
            draws = np.array(
                [
                    pool_structure.judge_mean(tables, d, columns, metric)
                    - pool_structure.judge_mean(tables, a, columns, metric)
                    for columns in boot
                ]
            )
            lo, hi = np.percentile(draws, [2.5, 97.5])
            cells.append(f"{pd_:.3f} / {pa:.3f} | {pd_ - pa:+.3f} | [{lo:+.3f}, {hi:+.3f}]")
        L.append(f"| {common.LABEL[d]} - {common.LABEL[a]} | " + " | ".join(cells) + " |")
    L.append("")


def main() -> None:
    L = ["# Accuracy gap and matched pairs", ""]
    accuracy(L)
    pairs(L)
    common.write_report("accuracy_and_pairs.md", "\n".join(L))


if __name__ == "__main__":
    main()
