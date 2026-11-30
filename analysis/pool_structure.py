#!/usr/bin/env python3

# SPDX-FileCopyrightText: 2026 Mirko Casu
#
# SPDX-License-Identifier: MIT

"""The nine Precision tests, one per bias, are not nine independent tests.

Part 1. The nine biases draw on three item pools, and inside a pool the item ids are the same.
If the unperturbed prompt is the same too, a judge's `baseline.first` verdicts agree across two
biases of the pool as often as the judge agrees with itself on a repeat (Precision). This holds
for two pools and not for the third, which the script checks without the prompts.

Part 2. The paradigm gap on Precision and on Robustness, tested once per pool instead of once
per bias. The bootstrap resamples the items of a pool together, so an item that appears in three
biases is drawn or left out in all three at once. Holm correction over the three pools.

Part 3. The same gap with each judge left out in turn.

    python analysis/pool_structure.py
"""

from __future__ import annotations

import numpy as np

import common
from dllm_judges.biases import BIASES
from dllm_judges.jsonl import read_rows
from dllm_judges.metrics import same_choice

POOLS = {
    "A (439 items)": ["position", "compassion_fade", "distraction"],
    "B (500 items)": ["verbosity", "fallacy"],
    "C (150 items)": ["sentiment", "bandwagon", "authority", "diversity"],
}
METRICS = ("Precision", "Robustness")
B_MACRO = 2000

Verdicts = dict[str, dict[str, dict[int, dict]]]
Tables = dict[tuple[str, str], np.ndarray]
Columns = dict[str, np.ndarray]


def load_verdicts() -> Verdicts:
    """The verdict rows of the six judges on the nine biases, as {judge: {bias: {item: row}}}."""
    return {
        judge: {
            bias: {int(r["idx"]): r for r in read_rows(common.VERDICTS_DIR / judge / f"{bias}.jsonl")}
            for biases in POOLS.values()
            for bias in biases
        }
        for judge in common.JUDGES
    }


def indicators(row: dict, bias: str) -> tuple[float | None, float | None]:
    """The Precision hit of an item and its Robustness, averaged over the perturbations of the item."""
    first = row["baseline"]["first"]["choice"]
    precision = same_choice(first, (row["baseline"].get("repeat") or {}).get("choice"))
    robust = BIASES[bias].robust
    values = [
        v for v in (robust(first, p["choice"]) for p in (row.get("perturbations") or {}).values()) if v is not None
    ]
    return precision, (float(np.mean(values)) if values else None)


def holm(pvalues: list[float]) -> list[float]:
    order = np.argsort(pvalues)
    adjusted, running = [0.0] * len(pvalues), 0.0
    for rank, index in enumerate(order):
        running = max(running, min(1.0, (len(pvalues) - rank) * pvalues[index]))
        adjusted[index] = running
    return adjusted


def pool_items(data: Verdicts, biases: list[str]) -> list[int]:
    return sorted(set(data[common.JUDGES[0]][biases[0]]))


def indicator_tables(data: Verdicts) -> Tables:
    """The indicators of every item as {(pool, metric): array (judges, biases of the pool, items)},
    with NaN where the item has no value."""
    tables = {}
    for name, biases in POOLS.items():
        items = pool_items(data, biases)
        for position, metric in enumerate(METRICS):
            table = np.full((len(common.JUDGES), len(biases), len(items)), np.nan)
            for a, judge in enumerate(common.JUDGES):
                for b, bias in enumerate(biases):
                    for c, idx in enumerate(items):
                        row = data[judge][bias].get(idx)
                        if row is not None:
                            value = indicators(row, bias)[position]
                            if value is not None:
                                table[a, b, c] = value
            tables[(name, metric)] = table
    return tables


def all_items(tables: Tables) -> Columns:
    """Every item of each pool once, as columns of the tables."""
    return {name: np.arange(tables[(name, METRICS[0])].shape[2]) for name in POOLS}


def resampled_items(tables: Tables, rng: np.random.Generator, n: int) -> list[Columns]:
    """`n` bootstrap draws of the items of each pool."""
    sizes = {name: len(columns) for name, columns in all_items(tables).items()}
    return [{name: rng.integers(0, size, size) for name, size in sizes.items()} for _ in range(n)]


def judge_mean(tables: Tables, judge: str, columns: Columns, metric: str) -> float:
    """A judge's mean over the nine biases, each with the same weight, as in the paper."""
    a = common.JUDGES.index(judge)
    values = []
    for name in POOLS:
        with np.errstate(invalid="ignore"):
            values += list(np.nanmean(tables[(name, metric)][a][:, columns[name]], axis=1))
    return float(np.mean(values))


def shared_prompts(L: list[str], data: Verdicts) -> None:
    L += ["## 1. Which biases share an item pool, and do they share the prompt?", ""]
    for name, biases in POOLS.items():
        sets = [set(data[common.JUDGES[0]][b]) for b in biases]
        assert all(s == sets[0] for s in sets), name
        L.append(f"- **Pool {name}**: {', '.join(biases)}, with the same item ids ({len(sets[0])} items).")
    L += [
        "",
        "The same ids do not make the unperturbed prompt the same. If the prompt is the same, a judge's",
        "`baseline.first` verdicts agree across two biases of the pool as often as the judge agrees",
        "with itself on a repeat, which is Precision. Below, `P` is the judge's Precision inside the pool",
        "and `cross` the agreement of its first verdicts between two biases of the pool.",
        "",
        "| judge | " + " | ".join(f"{n} P / cross" for n in POOLS) + " |",
        "|---|" + "---|" * len(POOLS),
    ]
    shared_query = {}
    for j in common.JUDGES:
        cells = []
        for name, biases in POOLS.items():
            cr = [v for b in biases for v in (indicators(r, b)[0] for r in data[j][b].values()) if v is not None]
            cross = []
            for i, a in enumerate(biases):
                for b in biases[i + 1 :]:
                    for idx in set(data[j][a]) & set(data[j][b]):
                        v = same_choice(
                            data[j][a][idx]["baseline"]["first"]["choice"],
                            data[j][b][idx]["baseline"]["first"]["choice"],
                        )
                        if v is not None:
                            cross.append(v)
            p, c = float(np.mean(cr)), float(np.mean(cross))
            shared_query.setdefault(name, []).append(c - p)
            cells.append(f"{p:.3f} / {c:.3f}")
        L.append(f"| {j} | " + " | ".join(cells) + " |")
    L += [""]
    for name in POOLS:
        gap = float(np.mean(shared_query[name]))
        verdict = (
            "so these biases share **the same prompt** and repeat one measurement"
            if abs(gap) < 0.02
            else "far below Precision, so these biases share the items but **not the unperturbed prompt**"
        )
        L.append(f"- Pool {name}: mean cross - P = {gap:+.3f} over the six judges, {verdict}.")
    L += [
        "",
        "Pools A and B cover five of the nine biases and hold two independent Precision measurements.",
        "Pool C shares items but not prompts, so its four biases are correlated through the items.",
        "The nine tests, one per bias, are therefore not independent.",
        "",
    ]


def gap_per_pool(L: list[str], tables: Tables, rng: np.random.Generator) -> None:
    L += [
        "## 2. The paradigm gap tested once per pool",
        "",
        "One test per pool instead of one per bias. The bootstrap resamples the items of a pool together,",
        f"so an item shared by three biases enters or leaves all three at once ({common.B:,} resamples, seed",
        f"{common.SEED}). Each draw averages every bias of the pool. Holm correction over the three pools.",
        "",
        "The paper prints these gaps with the intervals of section 3 of `paper_numbers.md`, from the",
        "resamples of Table 2. This section draws its own, so a bound can differ in the third decimal.",
        "",
    ]
    results = {metric: [] for metric in METRICS}
    for name in POOLS:
        for metric in METRICS:
            table = tables[(name, metric)]
            n = table.shape[2]

            def gap(columns: np.ndarray, table: np.ndarray = table) -> float:
                with np.errstate(invalid="ignore"):
                    by_judge = np.nanmean(np.nanmean(table[:, :, columns], axis=2), axis=1)
                return float(np.mean(by_judge[common.DIFFUSION_ROWS]) - np.mean(by_judge[common.AR_ROWS]))

            point = gap(np.arange(n))
            draws = np.array([gap(rng.integers(0, n, n)) for _ in range(common.B)])
            p = 2 * min(float((draws <= 0).mean()), float((draws >= 0).mean()))
            results[metric].append(
                {
                    "pool": name,
                    "n": n,
                    "gap": point,
                    "ci": (float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))),
                    "p": min(1.0, p),
                }
            )
    for metric, rows in results.items():
        adjusted = holm([r["p"] for r in rows])
        L += [f"### {metric}", "", "| pool | items | diffusion - AR | 95% CI | p | Holm |", "|---|---|---|---|---|---|"]
        for r, q in zip(rows, adjusted, strict=True):
            L.append(
                f"| {r['pool']} | {r['n']} | {r['gap']:+.3f} | [{r['ci'][0]:+.3f}, {r['ci'][1]:+.3f}] | "
                f"{r['p']:.4f} | {q:.4f}{' *' if q < 0.05 else ''} |"
            )
        L += ["", f"Significant after Holm: {sum(q < 0.05 for q in adjusted)}/3.", ""]


def gap_without_each_judge(L: list[str], tables: Tables, rng: np.random.Generator) -> None:
    L += [
        "## 3. The gap with each judge left out",
        "",
        "Each of the six judges is left out in turn, with the same bootstrap over the pools. The side of",
        "the judge left out is then a mean of two judges. The gap is averaged over the nine biases, as",
        "in the paper.",
        "",
        "| excluded | Precision gap | 95% CI | Robustness gap | 95% CI |",
        "|---|---|---|---|---|",
    ]

    def gap(excluded: str | None, columns: Columns, metric: str) -> float:
        diffusion, ar = (
            [judge_mean(tables, judge, columns, metric) for judge in side if judge != excluded]
            for side in (common.DIFFUSION, common.AR)
        )
        return float(np.mean(diffusion) - np.mean(ar))

    full = all_items(tables)
    boot = resampled_items(tables, rng, B_MACRO)
    for excluded in [None, *common.JUDGES]:
        cells = []
        for metric in METRICS:
            point = gap(excluded, full, metric)
            draws = np.array([gap(excluded, columns, metric) for columns in boot])
            cells.append(f"{point:+.3f} | [{np.percentile(draws, 2.5):+.3f}, {np.percentile(draws, 97.5):+.3f}]")
        L.append(f"| {excluded or 'none'} | " + " | ".join(cells) + " |")
    L += [
        "",
        f"This table uses {B_MACRO:,} resamples, because it computes the statistic six more times. The paper",
        "prints the row without claudehaiku45. With no judge left out it prints the intervals of section 3",
        "of `paper_numbers.md`, which can differ from the first row in the third decimal.",
        "",
    ]


def main() -> None:
    data = load_verdicts()
    tables = indicator_tables(data)
    rng = np.random.default_rng(common.SEED)
    L = ["# Item pools behind the nine biases", ""]
    shared_prompts(L, data)
    gap_per_pool(L, tables, rng)
    gap_without_each_judge(L, tables, rng)
    common.write_report("pool_structure.md", "\n".join(L) + "\n")


if __name__ == "__main__":
    main()
