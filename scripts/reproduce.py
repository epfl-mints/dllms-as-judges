#!/usr/bin/env python3

# SPDX-FileCopyrightText: 2026 Mirko Casu
#
# SPDX-License-Identifier: MIT

"""Recompute every number of the paper from the data in `data/`, with no model inference.

The script runs the five scripts of `analysis/` and writes their reports to `results/`:

  paper_numbers.md, paper_numbers.json   judge profile (Table 2), matched pairs, paradigm gaps,
                                         paradigm-bias regression, numbers quoted in the text
  accuracy_and_pairs.md                  Accuracy gap with its equivalence test, gaps by pair
  pool_structure.md                      the three item pools, and the gap tested in each pool
  human_agreement.md                     agreement among the annotators and the human ceiling
  generator_fixed_effects.md             the pooled regression with generator and judge fixed effects

The reports in `results/` are the ones behind the paper. The script writes them again with the
same content, so `git diff results/` shows whether the numbers are reproduced.

    python scripts/reproduce.py
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
ANALYSIS = REPO / "analysis"
RESULTS = REPO / "results"
STEPS = ["paper_numbers", "accuracy_and_pairs", "pool_structure", "human_agreement", "generator_fixed_effects"]


def main() -> None:
    for step in STEPS:
        print(f"[reproduce] {step}", flush=True)
        done = subprocess.run([sys.executable, str(ANALYSIS / f"{step}.py")], cwd=REPO, capture_output=True, text=True)
        if done.returncode != 0:
            sys.stderr.write(done.stdout + done.stderr)
            raise SystemExit(f"{step} failed")
    print(f"[reproduce] reports written to {RESULTS.relative_to(REPO)}/")


if __name__ == "__main__":
    main()
