#!/usr/bin/env python3

# SPDX-FileCopyrightText: 2026 Mirko Casu
#
# SPDX-License-Identifier: MIT

"""Agreement among the human annotators, on which Accuracy rests.

Four analyses of the annotations in `data/`, with no inference:

  1. the human ceiling: each annotator scored against the others in the way a judge is scored
     against the reference, so that the number is on the judges' scale;
  2. agreement between every pair of annotators, with the linearly weighted kappa of Accuracy,
     and again on the items where both pick a side;
  3. what the disagreements are: a tie against a choice, or a reversal;
  4. how the agreement of the judges where both pick a side, and their ranking, change with the
     reference: the five reference annotators, all six, or the majority label of the five.

    python analysis/human_agreement.py
"""

from __future__ import annotations

import random
import zlib
from collections import Counter, defaultdict
from itertools import combinations

import numpy as np

import common
from dllm_judges.jsonl import read_rows

REFERENCE = [f"Ann-{i}" for i in range(1, 6)]
LEFT_OUT = "Ann-6"
ANNOTATORS = [*REFERENCE, LEFT_OUT]
WEIGHTS = np.array([[1 - abs(x - y) / 2 for y in range(3)] for x in range(3)])

Annotations = dict[str, dict[str, str]]
Items = dict[str, tuple[int, str, str]]
Units = list[tuple[str, str]]
Scores = dict[tuple[int, str, str], float]


def load_annotations() -> tuple[Annotations, Items]:
    """The labels as {annotator: {item_id: label}}, where a label is a model key or "tie", and the
    items as {item_id: (prompt index, left model, right model)}, read from the item id
    `pool_<idx>_<pair>_<left>__<right>`.
    """
    meta = {}
    by_annotator: dict[str, dict[str, str]] = defaultdict(dict)
    for a in read_rows(common.ANNOTATIONS_PATH):
        item = a["item_id"]
        if item not in meta:
            _, idx, _, pair = item.split("_", 3)
            left, right = pair.split("__")
            meta[item] = (int(idx), left, right)
        by_annotator[a["annotator_id"]][item] = "tie" if a["decision"] == "tie" else a["winner_response_id"]
    assert set(by_annotator) == set(ANNOTATORS) and len(meta) == 120
    return dict(by_annotator), meta


def units_of(annotations: Annotations, annotators: list[str]) -> Units:
    """The annotations of `annotators`, one (item, label) per annotator and item."""
    return [(item, label) for who in annotators for item, label in annotations[who].items()]


def majority_units(annotations: Annotations) -> Units:
    """The most frequent label of the reference annotators on each item, "tie" included. An item
    whose vote is split evenly has no such label and is left out."""
    units = []
    for item in annotations[REFERENCE[0]]:
        top = Counter(annotations[who][item] for who in REFERENCE if item in annotations[who]).most_common()
        if len(top) == 1 or top[0][1] > top[1][1]:
            units.append((item, top[0][0]))
    return units


def ranks(item: str, meta: Items, label: str) -> int:
    """The position of a label on the axis first < tie < second, which does not depend on the
    left and right order that each annotator saw."""
    _, left, right = meta[item]
    first, second = sorted((left, right))
    return {first: 0, "tie": 1, second: 2}[label]


def judged(units: Units, meta: Items, scores: Scores, judge: str) -> list[dict]:
    """One row per unit the judge can be compared with: the source prompt, the human label, the
    verdict of the judge and the `ranks` of both.

    The verdict is the answer the judge scored higher, or "tie" for equal scores. A unit with an
    answer the judge did not score is left out.
    """
    rows = []
    for item, label in units:
        idx, left, right = meta[item]
        ls, rs = scores.get((idx, left, judge)), scores.get((idx, right, judge))
        if ls is None or rs is None:
            continue
        verdict = "tie" if ls == rs else (left if ls > rs else right)
        rows.append(
            {
                "prompt": idx,
                "human": label,
                "verdict": verdict,
                "pair": (ranks(item, meta, label), ranks(item, meta, verdict)),
            }
        )
    return rows


def kappa_weighted(pairs: list[tuple[int, int]]) -> float:
    """The linearly weighted Cohen kappa of the paper, on the three positions of `ranks`."""
    n = len(pairs)
    xm, ym = Counter(x for x, _ in pairs), Counter(y for _, y in pairs)
    ao = sum(1 - abs(x - y) / 2 for x, y in pairs) / n
    ae = sum((xm[x] / n) * (ym[y] / n) * (1 - abs(x - y) / 2) for x in (0, 1, 2) for y in (0, 1, 2))
    return (ao - ae) / (1 - ae)


def accuracy_rows(scores: list[dict]) -> dict[str, list[dict]]:
    """The annotations of the reference with the verdict of each judge, as rows of `judged`."""
    annotations, meta = load_annotations()
    units = units_of(annotations, REFERENCE)
    lookup = common.score_lookup(scores)
    return {j: judged(units, meta, lookup, j) for j in common.JUDGES}


def kappa_from_counts(counts):
    """The linearly weighted kappa of 3x3 count tables (rows: reference, columns: judge), with any leading shape."""
    n = counts.sum(axis=(-2, -1))
    observed = (counts * WEIGHTS).sum(axis=(-2, -1)) / n
    hm, jm = counts.sum(axis=-1) / n[..., None], counts.sum(axis=-2) / n[..., None]
    expected = np.einsum("...x,...y,xy->...", hm, jm, WEIGHTS)
    return (observed - expected) / (1 - expected)


def kappa_draws(rows: dict[str, list[dict]], rng: np.random.Generator):
    """The weighted kappa of each judge, its bootstrap over the source prompts as an array (judges,
    draws), and the number of prompts. One draw of the prompts serves the six judges."""
    prompts = sorted({r["prompt"] for j in common.JUDGES for r in rows[j]})
    counts = np.zeros((len(common.JUDGES), len(prompts), 3, 3))
    for a, j in enumerate(common.JUDGES):
        for r in rows[j]:
            counts[a, prompts.index(r["prompt"]), r["pair"][0], r["pair"][1]] += 1
    point = kappa_from_counts(counts.sum(axis=1))
    for a, j in enumerate(common.JUDGES):
        assert abs(point[a] - kappa_weighted([r["pair"] for r in rows[j]])) < 1e-12, j
    picks = rng.integers(0, len(prompts), size=(common.B, len(prompts)))
    multiplicity = np.stack([np.bincount(p, minlength=len(prompts)) for p in picks]).astype(float)
    boot = kappa_from_counts(np.einsum("bp,jpxy->bjxy", multiplicity, counts)).T
    return point, boot, len(prompts)


def cohen_ids(labels_a: list[str], labels_b: list[str]) -> float:
    """The unweighted Cohen kappa over the model keys, the statistic of the paper on the items where
    both annotators pick a side. It gives the "up to .83" of the paper."""
    n = len(labels_a)
    ca, cb = Counter(labels_a), Counter(labels_b)
    ao = sum(1 for x, y in zip(labels_a, labels_b, strict=True) if x == y) / n
    ae = sum((ca[c] / n) * (cb[c] / n) for c in set(labels_a) | set(labels_b))
    return (ao - ae) / (1 - ae)


def cluster_boot_se(pairs: list[tuple[int, int]], prompts: list[int], seed: int) -> float:
    """The bootstrap standard error over the 20 source prompts, resampled with replacement."""
    rng = random.Random(seed)
    by_prompt = defaultdict(list)
    for pair, prompt in zip(pairs, prompts, strict=True):
        by_prompt[prompt].append(pair)
    keys, draws = list(by_prompt), []
    for _ in range(common.B):
        sample = [p for k in (rng.choice(keys) for _ in keys) for p in by_prompt[k]]
        try:
            draws.append(kappa_weighted(sample))
        except ZeroDivisionError:
            continue
    mean = sum(draws) / len(draws)
    return (sum((d - mean) ** 2 for d in draws) / len(draws)) ** 0.5


def against(who: str, reference: list[str], annotations: Annotations, meta: Items) -> dict:
    """An annotator scored against the others of `reference`, in the way a judge is scored: the weighted
    kappa, the number of pairs and the bootstrap standard error, seeded by the annotator."""
    pairs, prompts = [], []
    for item, label in annotations[who].items():
        for other in reference:
            if other == who or item not in annotations[other]:
                continue
            pairs.append((ranks(item, meta, annotations[other][item]), ranks(item, meta, label)))
            prompts.append(meta[item][0])
    return {
        "k": kappa_weighted(pairs),
        "n": len(pairs),
        "se": cluster_boot_se(pairs, prompts, seed=zlib.crc32(who.encode())),
    }


def human_ceiling(L: list[str], annotations: Annotations, meta: Items, scores: Scores) -> list[str]:
    """Write section 1 and return the annotators ordered by their agreement with the others."""
    ceiling = {who: against(who, ANNOTATORS, annotations, meta) for who in ANNOTATORS}
    ceiling_5 = {who: against(who, REFERENCE, annotations, meta) for who in ANNOTATORS}
    order = sorted(ANNOTATORS, key=lambda who: -ceiling[who]["k"])
    L += [
        "## 1. The human ceiling, on the judges' scale",
        "",
        "A judge is scored against the soft reference of five annotators, one annotation per",
        "annotator per item. An annotator cannot be scored against itself, so the column to",
        "compare with the judges is `vs the soft reference`, which leaves out the annotator scored.",
        "",
        "| annotator | kappa_w vs the soft reference | n | SE | kappa_w vs the other five |",
        "|---|---|---|---|---|",
    ]
    for who in order:
        d, d5 = ceiling[who], ceiling_5[who]
        star = " (left out of the reference)" if who == LEFT_OUT else ""
        L.append(f"| {who}{star} | {d5['k']:.3f} | {d5['n']} | {d5['se']:.3f} | {d['k']:.3f} |")

    judge_k = {}
    for j in common.JUDGES:
        pairs = [r["pair"] for r in judged(units_of(annotations, REFERENCE), meta, scores, j)]
        judge_k[j] = (kappa_weighted(pairs), len(pairs))
    best_human = max(ceiling_5[w]["k"] for w in REFERENCE)
    L += [
        "",
        "The six judges, with the same statistic on the same 600 annotations. Their standard errors",
        "are in section 1 of `paper_numbers.md`.",
        "",
        "| judge | kappa_w | n |",
        "|---|---|---|",
    ]
    for j in sorted(common.JUDGES, key=lambda x: -judge_k[x][0]):
        k, n = judge_k[j]
        L.append(f"| {common.LABEL[j]} | {k:.3f} | {n} |")
    L += [
        "",
        f"Best judge {max(k for k, _ in judge_k.values()):.3f}, best annotator {best_human:.3f}, "
        f"annotator mean {sum(ceiling_5[w]['k'] for w in REFERENCE) / 5:.3f}. The best judge comes close",
        "to the mean annotator, so the task itself keeps these numbers low.",
    ]
    return order


def annotator_pairs(L: list[str], annotations: Annotations, meta: Items, order: list[str]) -> None:
    rows = []
    for a, b in combinations(order, 2):
        shared = sorted(set(annotations[a]) & set(annotations[b]))
        pairs = [(ranks(i, meta, annotations[a][i]), ranks(i, meta, annotations[b][i])) for i in shared]
        dec = [i for i in shared if annotations[a][i] != "tie" and annotations[b][i] != "tie"]
        rows.append(
            {
                "a": a,
                "b": b,
                "n": len(pairs),
                "k": kappa_weighted(pairs),
                "n_dec": len(dec),
                "k_dec": cohen_ids([annotations[a][i] for i in dec], [annotations[b][i] for i in dec]),
                "raw_dec": sum(1 for i in dec if annotations[a][i] == annotations[b][i]) / len(dec),
                "in5": a in REFERENCE and b in REFERENCE,
            }
        )
    rows.sort(key=lambda r: -r["k"])
    five = [r for r in rows if r["in5"]]
    L += [
        "",
        "## 2. Every pair of annotators",
        "",
        "`kappa_w` uses all the items of the pair. The decisive columns keep only the items where",
        "both pick a side, with the statistic the paper uses there, an unweighted Cohen kappa over",
        'the model keys. It gives the "up to .83" of the paper.',
        "",
        "| pair | n | kappa_w | n decisive | kappa (decisive) | raw agreement (decisive) |",
        "|---|---|---|---|---|---|",
    ]
    for r in rows:
        mark = "" if r["in5"] else "  (with the excluded annotator)"
        L.append(
            f"| {r['a']}-{r['b']}{mark} | {r['n']} | {r['k']:.3f} | {r['n_dec']} | "
            f"{r['k_dec']:.3f} | {r['raw_dec']:.3f} |"
        )
    L += [
        "",
        f"Over the ten pairs inside the soft reference: kappa_w from {min(r['k'] for r in five):.3f} to "
        f"{max(r['k'] for r in five):.3f}, mean {sum(r['k'] for r in five) / len(five):.3f}; "
        f"on decisive items only, from {min(r['k_dec'] for r in five):.3f} to "
        f"{max(r['k_dec'] for r in five):.3f}, mean {sum(r['k_dec'] for r in five) / len(five):.3f}.",
    ]


def disagreements(L: list[str], annotations: Annotations, meta: Items, order: list[str]) -> None:
    tie_vs_dec = reversal = agree = 0
    for a, b in combinations(REFERENCE, 2):
        for item in set(annotations[a]) & set(annotations[b]):
            x, y = ranks(item, meta, annotations[a][item]), ranks(item, meta, annotations[b][item])
            if x == y:
                agree += 1
            elif 1 in (x, y):
                tie_vs_dec += 1
            else:
                reversal += 1
    total = agree + tie_vs_dec + reversal
    disagree = tie_vs_dec + reversal
    L += [
        "",
        "## 3. What the annotators disagree about",
        "",
        f"Over the {total} pairs of annotations inside the soft reference ({len(REFERENCE)} annotators, "
        "ten pairs, 120 items each):",
        "",
        f"- identical verdict: {agree} ({agree / total:.1%})",
        f"- one ties, the other picks a side: {tie_vs_dec} ({tie_vs_dec / total:.1%} of all, "
        f"**{tie_vs_dec / disagree:.1%} of the disagreements**)",
        f"- reversal, one picks A and the other B: {reversal} ({reversal / total:.1%} of all, "
        f"{reversal / disagree:.1%} of the disagreements)",
        "",
        "Tie rates per annotator: "
        + ", ".join(
            f"{w} {sum(1 for v in annotations[w].values() if v == 'tie') / len(annotations[w]):.2f}" for w in order
        )
        + ".",
        "",
    ]


def decisive(rows: list[dict]) -> list[dict]:
    """The rows of `judged` where the label and the judge both pick a side."""
    return [r for r in rows if "tie" not in (r["human"], r["verdict"])]


def decisive_agreement(rows: list[dict]) -> float:
    """The share of the rows of `judged` where the judge picks the answer the label names, among those
    where both pick a side."""
    both = decisive(rows)
    return sum(r["verdict"] == r["human"] for r in both) / len(both)


def reference_and_ranking(L: list[str], annotations: Annotations, meta: Items, scores: Scores) -> None:
    L += [
        "## 4. Does the reference change the ranking?",
        "",
        "Each number is the agreement where both pick a side: among the pairs where the judge and the",
        "label both pick a side, the share where they pick the same answer. `five` is the soft",
        "reference of the paper, `six` adds back the annotator left out, and `majority` replaces the",
        "five annotations of an item with their majority label. An item whose vote is split evenly",
        "has no majority label and is left out.",
        "",
        "| judge | five | six | majority |",
        "|---|---|---|---|",
    ]
    units = {
        "five": units_of(annotations, REFERENCE),
        "six": units_of(annotations, ANNOTATORS),
        "majority": majority_units(annotations),
    }
    acc = {
        name: {j: decisive_agreement(judged(pairs, meta, scores, j)) for j in common.JUDGES}
        for name, pairs in units.items()
    }
    for j in sorted(common.JUDGES, key=lambda x: -acc["five"][x]):
        L.append(f"| {common.LABEL[j]} | {acc['five'][j]:.3f} | {acc['six'][j]:.3f} | {acc['majority'][j]:.3f} |")
    rank = {k: sorted(common.JUDGES, key=lambda x: -v[x]) for k, v in acc.items()}
    first = {order[0] for order in rank.values()}
    if all(order == rank["five"] for order in rank.values()):
        ranking = "The ranking is the same under the three references:"
    elif len(first) == 1:
        ranking = (
            f"{common.LABEL[first.pop()]} is first under the three references, and the order of the others changes:"
        )
    else:
        ranking = "The ranking changes with the reference:"
    L += [
        "",
        f"{len(units['majority'])} of the 120 items have a majority label, and it picks a side on "
        f"{sum(label != 'tie' for _, label in units['majority'])} of them.",
        ranking,
    ]
    L += [f"- {k}: " + " > ".join(common.LABEL[j] for j in v) for k, v in rank.items()]


def main() -> None:
    annotations, meta = load_annotations()
    scores = common.score_lookup(common.load_scores())
    L = [
        "# Agreement among the annotators",
        "",
        "`kappa_w` is the linearly weighted Cohen kappa of the paper on the axis",
        "`first < tie < second`. It is the statistic of Accuracy, so annotators and judges can be",
        f"compared. Standard errors come from a bootstrap over the 20 source prompts ({common.B:,}",
        "resamples). The annotators are ordered by their agreement with the others.",
        f"The annotator left out of the soft reference is **{LEFT_OUT}**.",
        "",
    ]
    order = human_ceiling(L, annotations, meta, scores)
    annotator_pairs(L, annotations, meta, order)
    disagreements(L, annotations, meta, order)
    reference_and_ranking(L, annotations, meta, scores)
    common.write_report("human_agreement.md", "\n".join(L) + "\n")


if __name__ == "__main__":
    main()
