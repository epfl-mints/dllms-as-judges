# SPDX-FileCopyrightText: 2026 Mirko Casu
#
# SPDX-License-Identifier: MIT

"""What the analysis scripts share: where the data are, the panel, how to read the scores, and the
regression."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path

import numpy as np

from dllm_judges.jsonl import read_rows

REPO = Path(__file__).resolve().parents[1]
DATA_DIR = REPO / "data"
VERDICTS_DIR = DATA_DIR / "calm_verdicts"
SCORES_PATH = DATA_DIR / "scoring_matrix.jsonl"
ANNOTATIONS_PATH = DATA_DIR / "human_annotations.jsonl"
OUT_DIR = REPO / "results"

DIFFUSION = ["mercury2", "llada21flash", "diffusiongemma"]
AR = ["claudehaiku45", "nemotron3super120b", "gemma426b"]
JUDGES = DIFFUSION + AR
PAIRS = list(zip(DIFFUSION, AR, strict=True))
GEMMA_PAIR = ("diffusiongemma", "gemma426b")
DIFFUSION_ROWS = [JUDGES.index(judge) for judge in DIFFUSION]
AR_ROWS = [JUDGES.index(judge) for judge in AR]
LABEL = {
    "mercury2": "Mercury-2",
    "llada21flash": "LLaDA-2.1-flash",
    "diffusiongemma": "DiffusionGemma",
    "claudehaiku45": "Claude-Haiku-4.5",
    "nemotron3super120b": "Nemotron-3-Super",
    "gemma426b": "Gemma-4-26B-A4B",
}

SEED = 20260917
B = 10000


def write_report(name: str, text: str) -> None:
    """Write a report to `results/` and print it."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / name).write_text(text)
    print(text)


def cell_key(row: dict) -> tuple[int, str, str]:
    """The item, the author and the judge of a cell of the score matrix."""
    return int(row["idx"]), row["completion_model"], row["judge_model"]


def load_scores(say: Callable[[str], None] = print) -> list[dict]:
    """The cells of the score matrix that hold a score. The matrix has 5,400 cells: 6 judges x 6
    answers x 150 prompts. The cells with no score are reported through `say`."""
    rows = read_rows(SCORES_PATH)
    keys = [cell_key(r) for r in rows]
    assert len(keys) == 5400 and len(set(keys)) == 5400, (len(keys), len(set(keys)))
    bad = [k for r, k in zip(rows, keys, strict=True) if not isinstance(r.get("score"), int | float)]
    if bad:
        say(f"cells without a score, dropped: {bad}")
    return [r for r in rows if isinstance(r.get("score"), int | float)]


def score_lookup(rows: list[dict]) -> dict[tuple[int, str, str], float]:
    return {cell_key(r): float(r["score"]) for r in rows}


GAMMA, LAMBDA = 2, 3


def regression(rows: list[dict], judges: list[str]):
    """The design of the paradigm-bias regression: intercept, mean score of the other judges on the same
    answer, self indicator (column `GAMMA`), and same-paradigm indicator with self left out (column
    `LAMBDA`). The clusters are the prompts."""
    by_cell = defaultdict(dict)
    for r in rows:
        by_cell[(int(r["idx"]), r["completion_model"])][r["judge_model"]] = float(r["score"])
    X, y, cl, jj = [], [], [], []
    for r in rows:
        if r["judge_model"] not in judges:
            continue
        others = [s for k, s in by_cell[(int(r["idx"]), r["completion_model"])].items() if k != r["judge_model"]]
        if not others:
            continue
        X.append(
            [1.0, sum(others) / len(others), float(bool(r["is_self"])), float(bool(r["is_same_paradigm_nonself"]))]
        )
        y.append(float(r["score"]))
        cl.append(int(r["idx"]))
        jj.append(r["judge_model"])
    return np.asarray(X), np.asarray(y), np.asarray(cl), np.asarray(jj)


def ols_cluster(X, y, cl):
    """OLS with standard errors clustered on the prompt, with the small-sample correction of statsmodels."""
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ coef
    bread = np.linalg.inv(X.T @ X)
    meat = np.zeros((X.shape[1], X.shape[1]))
    for g in np.unique(cl):
        m = cl == g
        s = X[m].T @ resid[m]
        meat += np.outer(s, s)
    n, k, groups = X.shape[0], X.shape[1], len(np.unique(cl))
    se = np.sqrt(np.diag(bread @ meat @ bread) * groups / (groups - 1) * (n - 1) / (n - k))
    r2 = 1 - (resid**2).sum() / ((y - y.mean()) ** 2).sum()
    return coef, se, r2


def p_normal(z: float) -> float:
    return math.erfc(abs(z) / math.sqrt(2))


def stars(p: float) -> str:
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""
