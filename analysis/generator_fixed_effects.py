#!/usr/bin/env python3

# SPDX-FileCopyrightText: 2026 Mirko Casu
#
# SPDX-License-Identifier: MIT

"""The pooled paradigm-bias regression, again with generator and judge fixed effects, which absorb
what is specific to each model. Same design and prompt-clustered standard errors as the main fit.

    python analysis/generator_fixed_effects.py
"""

import numpy as np

import common
from common import GAMMA, LAMBDA


def main() -> None:
    L = ["# Paradigm-bias regression with generator and judge fixed effects", ""]
    rows = common.load_scores(say=lambda note: L.append(note[0].upper() + note[1:] + "."))
    X, y, cl, jj = common.regression(rows, common.JUDGES)
    gen = np.array([r["completion_model"] for r in rows])
    assert len(gen) == len(y)
    G = np.column_stack([(gen == g).astype(float) for g in sorted(set(gen))[1:]])
    J = np.column_stack([(jj == j).astype(float) for j in common.JUDGES[1:]])
    designs = [
        ("design of the paper", X, GAMMA, LAMBDA),
        ("with generator fixed effects", np.column_stack([X, G]), GAMMA, LAMBDA),
        ("with generator and judge fixed effects", np.column_stack([X, G, J]), GAMMA, LAMBDA),
        (
            "with generator and judge fixed effects, without the mean score of the other judges",
            np.column_stack([X[:, [0, GAMMA, LAMBDA]], G, J]),
            1,
            2,
        ),
    ]
    L += [
        "",
        f"Scores in the fit: {len(y)}. Standard errors are clustered on the prompt, as in the main fit.",
        "",
        "| Design | gamma_self (SE) | p | lambda_P (SE) | p | R2 |",
        "|---|---|---|---|---|---|",
    ]
    for name, D, gi, li in designs:
        coef, se, r2 = common.ols_cluster(D, y, cl)
        L.append(
            f"| {name} | {coef[gi]:+.3f} ({se[gi]:.3f}) | {common.p_normal(coef[gi] / se[gi]):.4f} | "
            f"{coef[li]:+.3f} ({se[li]:.3f}) | {common.p_normal(coef[li] / se[li]):.4f} | {r2:.3f} |"
        )
    common.write_report("generator_fixed_effects.md", "\n".join(L) + "\n")


if __name__ == "__main__":
    main()
