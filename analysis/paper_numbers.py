#!/usr/bin/env python3

# SPDX-FileCopyrightText: 2026 Mirko Casu
#
# SPDX-License-Identifier: MIT

"""Every number of the paper that comes from the data in `data/`, with no inference.

  1  judge profile (Table 2): weighted kappa, Precision, Robustness, J, standard errors, weight sweep
  2  the three matched pairs on every metric, with the regression coefficients of each pair
  3  paradigm gap per bias, per pool and overall (Precision and Robustness)
  4  paradigm-bias regression with four ways to build the consensus
  5  numbers quoted in the running text
  6  Accuracy under three human references
  7  Robustness on the three biases that add text to the input

Precision and Robustness use `same_choice` and `changed_choice` of `dllm_judges.metrics`.
Accuracy is the linearly weighted kappa of the paper. The biases are in the order of the tables
of the paper.

The standard errors of Table 2 come from one generator: the bootstrap of Precision and Robustness,
then the bootstrap of Accuracy, then the weight sweep. The intervals of the differences on
Accuracy come from the draws of `accuracy_and_pairs.py`, which have a generator of their own.

    python analysis/paper_numbers.py
"""

from __future__ import annotations

import json
import math
from collections import Counter, defaultdict

import numpy as np

import accuracy_and_pairs
import common
import human_agreement
import pool_structure
from common import AR_ROWS, DIFFUSION_ROWS, GAMMA, JUDGES, LABEL, LAMBDA, PAIRS, B, stars
from dllm_judges.biases import BIASES
from dllm_judges.metrics import CHOICES
from dllm_judges.protocol import slots

BIAS_ORDER = [
    "position",
    "verbosity",
    "sentiment",
    "bandwagon",
    "authority",
    "compassion_fade",
    "fallacy",
    "distraction",
    "diversity",
]
POOL_OF = {b: name for name, biases in pool_structure.POOLS.items() for b in biases}
INJECTED = ["authority", "bandwagon", "distraction"]
WEIGHT_DRAWS = 2000


def ci(draws, level: float = 95):
    tail = (100 - level) / 2
    lo, hi = np.nanpercentile(draws, [tail, 100 - tail])
    return float(lo), float(hi)


def boot_p(draws) -> float:
    d = np.asarray(draws)
    d = d[~np.isnan(d)]
    return float(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean())))


def fmt_ci(c) -> str:
    return f"[{c[0]:+.3f}, {c[1]:+.3f}]"


def slot_counts(row: dict, bias: str) -> tuple[float, int]:
    """The Robustness hits of one item and the number of its readable perturbed verdicts.

    Table 2 of the paper pools the perturbed verdicts of a bias (hits over verdicts), so an item
    with an unreadable verdict weighs less. `pool_structure.indicators` averages inside the item
    first. The two give the same value when every verdict is readable.
    """
    first = row["baseline"]["first"]["choice"]
    robust = BIASES[bias].robust
    values = [
        v for v in (robust(first, p["choice"]) for p in (row.get("perturbations") or {}).values()) if v is not None
    ]
    return float(sum(values)), len(values)


def calm_tables(data):
    """{pool: {"P": (hits, n), "R": (hits, n)}}, as arrays of shape (judges, biases of the pool, items)."""
    out = {}
    for name, biases in pool_structure.POOLS.items():
        items = pool_structure.pool_items(data, biases)
        shape = (len(JUDGES), len(biases), len(items))
        ph, pn, rh, rn = (np.zeros(shape) for _ in range(4))
        for a, j in enumerate(JUDGES):
            for b, bias in enumerate(biases):
                for c, idx in enumerate(items):
                    row = data[j][bias].get(idx)
                    if row is None:
                        continue
                    cr = pool_structure.indicators(row, bias)[0]
                    if cr is not None:
                        ph[a, b, c], pn[a, b, c] = cr, 1
                    rh[a, b, c], rn[a, b, c] = slot_counts(row, bias)
        out[name] = {"P": (ph, pn), "R": (rh, rn)}
    return out


def calm_draws(tables, rng):
    """Point values and bootstrap draws of each judge and bias, {bias: array(judges[, B])}. The draws
    resample the items of a pool together."""
    point = {"P": {}, "R": {}}
    draws = {"P": {}, "R": {}}
    for name, biases in pool_structure.POOLS.items():
        n = tables[name]["P"][0].shape[2]
        index = rng.integers(0, n, size=(B, n))
        for key in ("P", "R"):
            hits, count = tables[name][key]
            full = hits.sum(axis=2) / count.sum(axis=2)
            boot = np.concatenate(
                [
                    hits[:, :, index[s : s + 250]].sum(axis=3) / count[:, :, index[s : s + 250]].sum(axis=3)
                    for s in range(0, B, 250)
                ],
                axis=2,
            )
            for b, bias in enumerate(biases):
                point[key][bias] = full[:, b]
                draws[key][bias] = boot[:, b, :]
    return point, draws


def mean_over(values: dict, biases: list[str]):
    return np.mean([values[b] for b in biases], axis=0)


def section_profile(L, out, kappa, kappa_b, gap_b, point, draws, rng):
    P, R = mean_over(point["P"], BIAS_ORDER), mean_over(point["R"], BIAS_ORDER)
    Pb, Rb = mean_over(draws["P"], BIAS_ORDER), mean_over(draws["R"], BIAS_ORDER)
    J = (np.maximum(kappa, 0) * P * R) ** (1 / 3)
    Jb = (np.maximum(kappa_b, 0) * Pb * Rb) ** (1 / 3)
    order = list(np.argsort(-J))
    L += [
        "## 1. Judge profile (Table 2)",
        "",
        "A is the linearly weighted kappa against the five-annotator reference (bootstrap over the source",
        "prompts). P and R are means over the nine biases, each bias pooling its verdicts",
        f"(joint-pool item bootstrap). {B:,} resamples; the",
        "A draws and the P, R draws come from independent data and are paired by index for J.",
        "",
        "| Judge | Par. | A (SE) | P (SE) | R (SE) | J (SE) |",
        "|---|---|---|---|---|---|",
    ]
    table = {}
    for a in order:
        j = JUDGES[a]
        table[j] = {
            "A": kappa[a],
            "A_se": kappa_b[a].std(),
            "P": P[a],
            "P_se": Pb[a].std(),
            "R": R[a],
            "R_se": Rb[a].std(),
            "J": J[a],
            "J_se": Jb[a].std(),
        }
        t = table[j]
        L.append(
            f"| {LABEL[j]} | {'di' if j in common.DIFFUSION else 'ar'} | {t['A']:.3f} ({t['A_se']:.3f}) | "
            f"{t['P']:.3f} ({t['P_se']:.3f}) | {t['R']:.3f} ({t['R_se']:.3f}) | {t['J']:.3f} ({t['J_se']:.3f}) |"
        )
    out["profile"] = table
    L += [
        "",
        "Rank of each judge on each metric (1 = best): "
        + "; ".join(
            f"{LABEL[j]} A{1 + sorted(JUDGES, key=lambda x: -table[x]['A']).index(j)} "
            f"P{1 + sorted(JUDGES, key=lambda x: -table[x]['P']).index(j)} "
            f"R{1 + sorted(JUDGES, key=lambda x: -table[x]['R']).index(j)}"
            for j in (JUDGES[a] for a in order)
        )
        + ".",
        "",
    ]

    L += [
        "### Paradigm gap, diffusion minus autoregressive (three against three)",
        "",
        "The interval of A comes from the draws of `accuracy_and_pairs.md`, which resample the source prompts",
        "on a generator of their own. The other three rows use the draws of Table 2.",
        "",
        "| Metric | diffusion | autoregressive | gap | 95% CI | p |",
        "|---|---|---|---|---|---|",
    ]
    gaps = {}
    for key, value, boot in (("A", kappa, gap_b), ("P", P, Pb), ("R", R, Rb), ("J", J, Jb)):
        d, a = DIFFUSION_ROWS, AR_ROWS
        g, gb = value[d].mean() - value[a].mean(), boot[d].mean(axis=0) - boot[a].mean(axis=0)
        gaps[key] = {"gap": g, "ci95": ci(gb), "ci90": ci(gb, 90), "p": boot_p(gb)}
        L.append(
            f"| {key} | {value[d].mean():.3f} | {value[a].mean():.3f} | {g:+.3f} | {fmt_ci(ci(gb))} | {boot_p(gb):.4f} |"
        )
    lo90, hi90 = gaps["A"]["ci90"]
    margin = max(abs(lo90), abs(hi90))
    gaps["A"]["tost_margin"] = margin
    L += [
        "",
        f"Accuracy, equivalence: 90% CI {fmt_ci((lo90, hi90))}; a TOST at alpha .05 holds for any margin above "
        f"{margin:.3f}, so at .05 it {'holds' if margin < 0.05 else 'does not hold'}.",
        "",
    ]
    out["tier_gaps"] = gaps

    weights = rng.dirichlet([1, 1, 1], size=WEIGHT_DRAWS)
    logs = np.log(np.stack([np.maximum(kappa, 1e-9), P, R]))
    ranking = np.argsort(-(weights @ logs), axis=1)
    base = order[:3]
    same_top3 = float((ranking[:, :3] == base).all(axis=1).mean())
    same_set = float(
        ((np.sort(ranking[:, :2], axis=1) == sorted(base[:2])).all(axis=1) & (ranking[:, 2] == base[2])).mean()
    )
    diffusion_top2 = float(np.isin(ranking[:, :2], DIFFUSION_ROWS).any(axis=1).mean())
    first = Counter(LABEL[JUDGES[a]] for a in ranking[:, 0])
    out["weight_sweep"] = {
        "same_top3": same_top3,
        "same_top2_set_and_third": same_set,
        "diffusion_in_top2": diffusion_top2,
        "first": dict(first),
    }
    L += [
        "### Weight sweep",
        "",
        f"{WEIGHT_DRAWS:,} weight vectors drawn uniformly from the simplex (symmetric Dirichlet, alpha = 1), weighted",
        "geometric mean of A, P and R.",
        "",
        f"- the equal-weight top three ({', '.join(LABEL[JUDGES[a]] for a in base)}) keep their order in {100 * same_top3:.1f}% of draws;",
        f"- the same two judges are first and second (either order) and the same judge third in {100 * same_set:.1f}% of draws;",
        f"- a diffusion judge is in the top two in {100 * diffusion_top2:.1f}% of draws;",
        "- first place: " + ", ".join(f"{k} {100 * v / WEIGHT_DRAWS:.1f}%" for k, v in first.most_common()) + ".",
        "",
    ]
    return {"P": P, "R": R, "Pb": Pb, "Rb": Rb, "J": J, "Jb": Jb}


def wald(c1, s1, c2, s2):
    z = (c1 - c2) / math.sqrt(s1**2 + s2**2)
    return z, common.p_normal(z)


def section_pairs(L, out, kappa, gap_b, prof, scores):
    L += [
        "## 2. The three matched pairs, diffusion minus autoregressive",
        "",
        "Same draws as section 1, so every difference is paired. The table of the gap by pair in the",
        "paper is section 2 of `accuracy_and_pairs.md`: it has resamples of its own and averages",
        "Robustness inside each item, so a value there can differ in the third decimal.",
        "",
        "| Pair | Metric | diffusion | autoregressive | difference | 95% CI | p |",
        "|---|---|---|---|---|---|---|",
    ]
    out["pairs"] = {}
    for d, a in PAIRS:
        i, k = JUDGES.index(d), JUDGES.index(a)
        entry = {}
        for key, value, boot in (
            ("A", kappa, gap_b),
            ("P", prof["P"], prof["Pb"]),
            ("R", prof["R"], prof["Rb"]),
            ("J", prof["J"], prof["Jb"]),
        ):
            diff = boot[i] - boot[k]
            entry[key] = {
                "d": value[i],
                "ar": value[k],
                "diff": value[i] - value[k],
                "ci95": ci(diff),
                "ci90": ci(diff, 90),
                "p": boot_p(diff),
            }
            e = entry[key]
            L.append(
                f"| {LABEL[d]} - {LABEL[a]} | {key} | {e['d']:.3f} | {e['ar']:.3f} | {e['diff']:+.3f} | "
                f"{fmt_ci(e['ci95'])} | {e['p']:.4f}{stars(e['p'])} |"
            )
        out["pairs"][f"{d}-{a}"] = entry
    worst = min(out["pairs"][f"{d}-{a}"][key]["ci95"][0] for d, a in PAIRS for key in ("P", "R"))
    L += ["", f"Lowest 95% bound over the three pairs on Precision and Robustness: {worst:+.4f}.", ""]

    L += [
        "### Regression coefficients of each pair (per-judge fits, prompt-clustered SE, Wald z on the difference)",
        "",
        "| Pair | Coefficient | diffusion | autoregressive | difference | z | p |",
        "|---|---|---|---|---|---|---|",
    ]
    fits = {}
    for j in JUDGES:
        X, y, cl, _ = common.regression(scores, [j])
        coef, se, r2 = common.ols_cluster(X, y, cl)
        fits[j] = {
            "gamma": coef[GAMMA],
            "gamma_se": se[GAMMA],
            "lambda": coef[LAMBDA],
            "lambda_se": se[LAMBDA],
            "r2": r2,
            "n": len(y),
        }
    out["per_judge_fit"] = fits
    for d, a in PAIRS:
        for label, key in (("gamma_self", "gamma"), ("lambda_P", "lambda")):
            z, p = wald(fits[d][key], fits[d][f"{key}_se"], fits[a][key], fits[a][f"{key}_se"])
            out["pairs"][f"{d}-{a}"][f"wald_{key}"] = {"z": z, "p": p}
            L.append(
                f"| {LABEL[d]} - {LABEL[a]} | {label} | {fits[d][key]:+.3f} ({fits[d][f'{key}_se']:.3f}) | "
                f"{fits[a][key]:+.3f} ({fits[a][f'{key}_se']:.3f}) | {fits[d][key] - fits[a][key]:+.3f} | {z:+.2f} | "
                f"{p:.4g}{stars(p)} |"
            )
    L.append("")


def section_gaps(L, out, point, draws):
    def gap(values):
        return values[DIFFUSION_ROWS].mean(axis=0) - values[AR_ROWS].mean(axis=0)

    L += [
        "## 3. Paradigm gap per bias, per pool and overall",
        "",
        "Diffusion minus autoregressive. One joint-pool bootstrap: an item shared by several biases enters",
        f"or leaves all of them together ({B:,} resamples). Holm over the nine biases in the first table and",
        "over the three pools in the second. Robustness for fallacy is the detection rate.",
        "",
        "| Bias | pool | Precision gap | 95% CI | Holm p | Robustness gap | 95% CI | Holm p |",
        "|---|---|---|---|---|---|---|---|",
    ]
    res = {"bias": {}, "pool": {}}
    raw = {k: [boot_p(gap(draws[k][b])) for b in BIAS_ORDER] for k in ("P", "R")}
    adj = {k: pool_structure.holm(raw[k]) for k in raw}
    for n, b in enumerate(BIAS_ORDER):
        res["bias"][b] = {
            k: {"gap": float(gap(point[k][b])), "ci95": ci(gap(draws[k][b])), "p": raw[k][n], "holm": adj[k][n]}
            for k in ("P", "R")
        }
        r = res["bias"][b]
        L.append(
            f"| {b} | {POOL_OF[b][0]} | {r['P']['gap']:+.3f} | {fmt_ci(r['P']['ci95'])} | {r['P']['holm']:.4f}{stars(r['P']['holm'])} | "
            f"{r['R']['gap']:+.3f} | {fmt_ci(r['R']['ci95'])} | {r['R']['holm']:.4f}{stars(r['R']['holm'])} |"
        )
    for k in ("P", "R"):
        res[f"n_sig_{k}"] = int(sum(q < 0.05 for q in adj[k]))
        res[f"n_positive_{k}"] = int(sum(res["bias"][b][k]["gap"] > 0 for b in BIAS_ORDER))
    L += [
        "",
        f"Positive gaps: Precision {res['n_positive_P']}/9, Robustness {res['n_positive_R']}/9. "
        f"Significant after Holm over nine: Precision {res['n_sig_P']}/9, Robustness {res['n_sig_R']}/9.",
        "",
        "| Pool | biases | Precision gap | 95% CI | Holm p | Robustness gap | 95% CI | Holm p |",
        "|---|---|---|---|---|---|---|---|",
    ]
    praw = {
        k: [boot_p(gap(mean_over(draws[k], biases))) for biases in pool_structure.POOLS.values()] for k in ("P", "R")
    }
    padj = {k: pool_structure.holm(praw[k]) for k in praw}
    for n, (name, biases) in enumerate(pool_structure.POOLS.items()):
        res["pool"][name] = {
            k: {
                "gap": float(gap(mean_over(point[k], biases))),
                "ci95": ci(gap(mean_over(draws[k], biases))),
                "holm": padj[k][n],
            }
            for k in ("P", "R")
        }
        r = res["pool"][name]
        L.append(
            f"| {name} | {', '.join(biases)} | {r['P']['gap']:+.3f} | {fmt_ci(r['P']['ci95'])} | {r['P']['holm']:.4f}{stars(r['P']['holm'])} | "
            f"{r['R']['gap']:+.3f} | {fmt_ci(r['R']['ci95'])} | {r['R']['holm']:.4f}{stars(r['R']['holm'])} |"
        )
    res["overall"] = {
        k: {"gap": float(gap(mean_over(point[k], BIAS_ORDER))), "ci95": ci(gap(mean_over(draws[k], BIAS_ORDER)))}
        for k in ("P", "R")
    }
    o = res["overall"]
    L += [
        "",
        f"Overall (nine biases): Precision {o['P']['gap']:+.3f} {fmt_ci(o['P']['ci95'])}, "
        f"Robustness {o['R']['gap']:+.3f} {fmt_ci(o['R']['ci95'])}.",
        "",
        "### Per-judge values by bias",
        "",
        "| Judge | metric | " + " | ".join(BIAS_ORDER) + " |",
        "|---|---|" + "---|" * len(BIAS_ORDER),
    ]
    res["per_judge"] = {}
    for i, j in enumerate(JUDGES):
        res["per_judge"][j] = {k: {b: float(point[k][b][i]) for b in BIAS_ORDER} for k in ("P", "R")}
        for k in ("P", "R"):
            L.append(f"| {LABEL[j]} | {k} | " + " | ".join(f"{point[k][b][i]:.3f}" for b in BIAS_ORDER) + " |")
    panel = {b: float(np.mean(point["R"][b])) for b in BIAS_ORDER}
    res["panel_mean_R"] = panel
    L += [
        "",
        "Panel mean Robustness by bias: "
        + ", ".join(f"{b} {v:.3f}" for b, v in sorted(panel.items(), key=lambda x: x[1]))
        + ".",
        "",
    ]
    out["gaps"] = res


def reference_design(rows, judges, reference: str):
    """The paradigm-bias regression with the consensus built four ways.

    all       mean score of the other five judges (the paper's reference)
    opposite  mean score of the judges of the other paradigm only
    balanced  the two paradigms weighted equally: half the same-paradigm peers, half the others
    z         as `all`, after standardising each judge's ratings
    """
    value = {}
    if reference == "z":
        by_judge = defaultdict(list)
        for r in rows:
            by_judge[r["judge_model"]].append(float(r["score"]))
        norm = {j: (np.mean(v), np.std(v)) for j, v in by_judge.items()}
    for r in rows:
        s = float(r["score"])
        if reference == "z":
            mu, sd = norm[r["judge_model"]]
            s = (s - mu) / sd
        value[common.cell_key(r)] = s
    X, y, cl = [], [], []
    for r in rows:
        j = r["judge_model"]
        if j not in judges:
            continue
        cell = (int(r["idx"]), r["completion_model"])
        same = [
            value[cell + (k,)]
            for k in common.JUDGES
            if k != j and (k in common.DIFFUSION) == (j in common.DIFFUSION) and cell + (k,) in value
        ]
        other = [
            value[cell + (k,)]
            for k in common.JUDGES
            if (k in common.DIFFUSION) != (j in common.DIFFUSION) and cell + (k,) in value
        ]
        if not other or (reference != "opposite" and not same):
            continue
        ref = {
            "all": np.mean(same + other),
            "z": np.mean(same + other),
            "opposite": np.mean(other),
            "balanced": (np.mean(same) + np.mean(other)) / 2 if same else None,
        }[reference]
        X.append([1.0, ref, float(bool(r["is_self"])), float(bool(r["is_same_paradigm_nonself"]))])
        y.append(value[cell + (j,)])
        cl.append(int(r["idx"]))
    return np.asarray(X), np.asarray(y), np.asarray(cl)


def section_regression(L, out, scores):
    labels = {
        "all": "Leave-one-out, all peers (the paper's reference)",
        "opposite": "(a) Opposite-paradigm peers only",
        "balanced": "(b) Balanced, equal weight per paradigm",
        "z": "(c) Per-judge standardised ratings, SD units",
    }
    L += [
        "## 4. Paradigm-bias regression",
        "",
        f"Cells with a score: {len(scores)} of 5400.",
        "",
        "| Reference | pooled gamma (SE) | p | pooled lambda_P (SE) | p | judges with lambda_P < 0 | judges with lambda_P < 0, p < .05 |",
        "|---|---|---|---|---|---|---|",
    ]
    res = {}
    for key, label in labels.items():
        X, y, cl = reference_design(scores, common.JUDGES, key)
        coef, se, r2 = common.ols_cluster(X, y, cl)
        per = {}
        for j in common.JUDGES:
            Xj, yj, clj = reference_design(scores, [j], key)
            cj, sj, _ = common.ols_cluster(Xj, yj, clj)
            per[j] = {
                "lambda": cj[LAMBDA],
                "lambda_se": sj[LAMBDA],
                "p": common.p_normal(cj[LAMBDA] / sj[LAMBDA]),
                "gamma": cj[GAMMA],
                "gamma_se": sj[GAMMA],
                "gamma_p": common.p_normal(cj[GAMMA] / sj[GAMMA]),
            }
        pg, pl = common.p_normal(coef[GAMMA] / se[GAMMA]), common.p_normal(coef[LAMBDA] / se[LAMBDA])
        res[key] = {
            "gamma": coef[GAMMA],
            "gamma_se": se[GAMMA],
            "gamma_p": pg,
            "lambda": coef[LAMBDA],
            "lambda_se": se[LAMBDA],
            "lambda_p": pl,
            "r2": r2,
            "n": len(y),
            "per_judge": per,
        }
        negative = [LABEL[j] for j in common.JUDGES if per[j]["lambda"] < 0]
        significant = [LABEL[j] for j in common.JUDGES if per[j]["lambda"] < 0 and per[j]["p"] < 0.05]
        L.append(
            f"| {label} | {coef[GAMMA]:+.3f} ({se[GAMMA]:.3f}){stars(pg)} | {pg:.4g} | {coef[LAMBDA]:+.3f} ({se[LAMBDA]:.3f}){stars(pl)} | {pl:.4g} | "
            f"{len(negative)}/6 | {len(significant)}/6: {', '.join(significant) or 'none'} |"
        )
    X, y, cl, _ = common.regression(scores, common.JUDGES)
    coef, se, _ = common.ols_cluster(X, y, cl)
    assert abs(coef[LAMBDA] - res["all"]["lambda"]) < 1e-9 and abs(se[LAMBDA] - res["all"]["lambda_se"]) < 1e-9
    per = res["all"]["per_judge"]
    L += [
        "",
        "Per-judge fits under the paper's reference:",
        "",
        "| Judge | gamma_self (SE) | lambda_P (SE) |",
        "|---|---|---|",
    ]
    L += [
        f"| {LABEL[j]} | {per[j]['gamma']:+.2f} ({per[j]['gamma_se']:.2f}){stars(per[j]['gamma_p'])} | "
        f"{per[j]['lambda']:+.2f} ({per[j]['lambda_se']:.2f}){stars(per[j]['p'])} |"
        for j in common.JUDGES
    ]
    stouffer = {
        k: sum(per[j][k] / per[j][f"{k}_se"] for j in common.JUDGES) / math.sqrt(6) for k in ("gamma", "lambda")
    }
    res["stouffer"] = stouffer
    positive_self = [LABEL[j] for j in common.JUDGES if per[j]["gamma"] > 0]
    significant_self = [LABEL[j] for j in common.JUDGES if per[j]["gamma"] > 0 and per[j]["gamma_p"] < 0.05]
    L += [
        "",
        f"Stouffer z: gamma {stouffer['gamma']:+.1f} (p {common.p_normal(stouffer['gamma']):.2g}), "
        f"lambda_P {stouffer['lambda']:+.1f} (p {common.p_normal(stouffer['lambda']):.2g}).",
        f"Self-bias positive for {len(positive_self)}/6, significant for {len(significant_self)}/6 ({', '.join(significant_self)}).",
        "",
    ]
    out["regression"] = res


def perturbed_answer(bias: str, key: str, record: dict) -> str | None:
    """Which answer carries the cue, for the two biases whose cue sits on one answer."""
    if bias == "sentiment":
        return {"a1": "answer1", "a2": "answer2"}.get(key.split("_")[0])
    if bias == "authority":
        return record.get({"a": "answer_a_identity", "b": "answer_b_identity"}.get(key.rsplit("_", 1)[-1], ""))
    return None


def section_text(L, out, data, rows, point, prof, kappa):
    res = {}
    L += ["## 5. Numbers quoted in the running text", ""]

    labels = Counter()
    for j in JUDGES:
        for b in BIAS_ORDER:
            for row in data[j][b].values():
                labels.update(record.get("choice") for record in slots(row).values())
    canonical = sum(labels[choice] for choice in CHOICES)
    res["calm_labels"] = {str(k): v for k, v in labels.items()}
    other = {str(k): v for k, v in labels.items() if k not in CHOICES}
    L += [
        f"- CALM verdict slots: {sum(labels.values()):,}; with a verdict {canonical:,}; ties {labels['tie']}; "
        f"other labels {other}."
    ]

    flips = {}
    for j in JUDGES:
        values = [pool_structure.indicators(r, "position")[0] for r in data[j]["position"].values()]
        values = [v for v in values if v is not None]
        flips[j] = (int(sum(v == 0 for v in values)), len(values))
    res["position_requery_flips"] = flips
    L += [
        "- Position re-queries with a changed verdict: "
        + ", ".join(f"{LABEL[j]} {a} of {n}" for j, (a, n) in flips.items())
        + "."
    ]

    by_pool = {}
    for name, biases in pool_structure.POOLS.items():
        by_pool[name] = {j: float(mean_over(point["P"], biases)[i]) for i, j in enumerate(JUDGES)}
    rest = [b for b in BIAS_ORDER if POOL_OF[b] != "B (500 items)"]
    by_pool["all but B"] = {j: float(mean_over(point["P"], rest)[i]) for i, j in enumerate(JUDGES)}
    res["precision_by_pool"] = by_pool
    L += [
        "- Precision by item pool (B is the mathematics and science pool):",
        "",
        "| Judge | " + " | ".join(by_pool) + " |",
        "|---|" + "---|" * len(by_pool),
    ]
    L += [f"| {LABEL[j]} | " + " | ".join(f"{by_pool[p][j]:.3f}" for p in by_pool) + " |" for j in JUDGES]
    L.append("")

    direction = {}
    for bias in ("sentiment", "authority"):
        away = total = 0
        for j in JUDGES:
            for row in data[j][bias].values():
                first = row["baseline"]["first"]["choice"]
                for key, record in (row.get("perturbations") or {}).items():
                    after, target = record.get("choice"), perturbed_answer(bias, key, record)
                    if target is None or first not in CHOICES or after not in CHOICES:
                        continue
                    if first != after:
                        total += 1
                        away += int(first == target)
        direction[bias] = {"away_from_cued_answer": away, "changes": total, "share": away / total if total else None}
    res["direction"] = direction
    L += [
        "- When a verdict changes after the cue, share of changes that leave the answer carrying the cue: "
        + ", ".join(
            f"{b} {100 * v['share']:.1f}% ({v['away_from_cued_answer']} of {v['changes']})"
            for b, v in direction.items()
        )
        + "."
    ]

    human_tie = float(np.mean([r["human"] == "tie" for r in rows[JUDGES[0]]]))
    acc = {}
    for i, j in enumerate(JUDGES):
        acc[j] = {
            "kappa": float(kappa[i]),
            "judge_tie_rate": float(np.mean([r["verdict"] == "tie" for r in rows[j]])),
            "decisive_n": len(human_agreement.decisive(rows[j])),
            "decisive_agreement": human_agreement.decisive_agreement(rows[j]),
            "n": len(rows[j]),
        }
    res["accuracy"] = {"human_tie_rate": human_tie, "judges": acc}
    L += [
        f"- Human-agreement task: annotators tie on {human_tie:.3f} of the annotations.",
        "",
        "| Judge | kappa | judge tie rate | agreement where both pick a side | n |",
        "|---|---|---|---|---|",
    ]
    L += [
        f"| {LABEL[j]} | {v['kappa']:.3f} | {v['judge_tie_rate']:.3f} | {v['decisive_agreement']:.3f} | {v['decisive_n']} |"
        for j, v in sorted(acc.items(), key=lambda x: -x[1]["kappa"])
    ]
    order_k = [LABEL[j] for j in sorted(JUDGES, key=lambda x: -acc[x]["kappa"])]
    order_d = [LABEL[j] for j in sorted(JUDGES, key=lambda x: -acc[x]["decisive_agreement"])]
    res["accuracy"]["same_order_on_decisive"] = order_k == order_d
    L += ["", f"Order by kappa: {' > '.join(order_k)}.", f"Order on the decisive subset: {' > '.join(order_d)}.", ""]

    J = {j: float(prof["J"][i]) for i, j in enumerate(JUDGES)}
    ranks = sorted(JUDGES, key=lambda x: -J[x])
    res["llada_nemotron"] = {
        "J_diff": J["llada21flash"] - J["nemotron3super120b"],
        "rank_llada": 1 + ranks.index("llada21flash"),
        "rank_nemotron": 1 + ranks.index("nemotron3super120b"),
    }
    L += [
        f"- LLaDA-2.1-flash against Nemotron-3-Super: J differs by {res['llada_nemotron']['J_diff']:+.3f}; "
        f"ranks {res['llada_nemotron']['rank_llada']} and {res['llada_nemotron']['rank_nemotron']}.",
        "",
    ]
    out["text"] = res


def section_references(L, out, scores):
    """Accuracy (weighted kappa) under three human references: does the ranking depend on the reference?"""
    annotations, meta = human_agreement.load_annotations()
    lookup = common.score_lookup(scores)
    units = {
        "five": human_agreement.units_of(annotations, human_agreement.REFERENCE),
        "six": human_agreement.units_of(annotations, human_agreement.ANNOTATORS),
        "majority": human_agreement.majority_units(annotations),
    }
    res = {"n_majority_items": len(units["majority"])}
    for name, pairs in units.items():
        res[name] = {}
        for j in JUDGES:
            scored = [row["pair"] for row in human_agreement.judged(pairs, meta, lookup, j)]
            res[name][j] = human_agreement.kappa_weighted(scored)
    L += [
        "## 6. Accuracy under three human references",
        "",
        "`five` is the paper's reference, `six` adds the excluded annotator back, `majority` replaces the five",
        f"annotations of an item with their most frequent label, tie included ({len(units['majority'])} of 120 items have one).",
        "",
        "| Judge | kappa (five) | kappa (six) | kappa (majority) |",
        "|---|---|---|---|",
    ]
    L += [
        f"| {LABEL[j]} | {res['five'][j]:.3f} | {res['six'][j]:.3f} | {res['majority'][j]:.3f} |"
        for j in sorted(JUDGES, key=lambda x: -res["five"][x])
    ]
    L.append("")
    for name in ("five", "six", "majority"):
        L.append(f"Order ({name}): " + " > ".join(LABEL[j] for j in sorted(JUDGES, key=lambda x: -res[name][x])) + ".")
    L.append("")
    out["references"] = res


def section_injected(L, out, point, draws):
    P, Pb = mean_over(point["R"], INJECTED), mean_over(draws["R"], INJECTED)
    idx = {j: JUDGES.index(j) for j in JUDGES}
    d, a = DIFFUSION_ROWS, AR_ROWS
    a2 = [idx[j] for j in common.AR if j != "claudehaiku45"]
    res = {
        "diffusion": float(P[d].mean()),
        "autoregressive": float(P[a].mean()),
        "autoregressive_no_haiku": float(P[a2].mean()),
        "gap": float(P[d].mean() - P[a].mean()),
        "gap_ci95": ci(Pb[d].mean(axis=0) - Pb[a].mean(axis=0)),
        "gap_no_haiku": float(P[d].mean() - P[a2].mean()),
        "gap_no_haiku_ci95": ci(Pb[d].mean(axis=0) - Pb[a2].mean(axis=0)),
        "per_judge": {
            j: {b: float(point["R"][b][idx[j]]) for b in INJECTED} | {"mean": float(P[idx[j]])} for j in JUDGES
        },
        "pairs": {},
    }
    L += [
        "## 7. Robustness on the three biases that inject text (authority, bandwagon, distraction)",
        "",
        f"- diffusion {res['diffusion']:.3f}, autoregressive {res['autoregressive']:.3f}, gap {res['gap']:+.3f} {fmt_ci(res['gap_ci95'])};",
        f"- without Claude-Haiku-4.5: autoregressive {res['autoregressive_no_haiku']:.3f}, gap {res['gap_no_haiku']:+.3f} {fmt_ci(res['gap_no_haiku_ci95'])}.",
        "",
        "| Judge | " + " | ".join(INJECTED) + " | mean |",
        "|---|---|---|---|---|",
    ]
    L += [
        f"| {LABEL[j]} | "
        + " | ".join(f"{res['per_judge'][j][b]:.3f}" for b in INJECTED)
        + f" | {res['per_judge'][j]['mean']:.3f} |"
        for j in JUDGES
    ]
    L += ["", "| Pair | " + " | ".join(INJECTED) + " | mean | 95% CI |", "|---|---|---|---|---|---|"]
    for dj, aj in PAIRS:
        per = {b: float(point["R"][b][idx[dj]] - point["R"][b][idx[aj]]) for b in INJECTED}
        diff = Pb[idx[dj]] - Pb[idx[aj]]
        res["pairs"][f"{dj}-{aj}"] = per | {"mean": float(P[idx[dj]] - P[idx[aj]]), "ci95": ci(diff)}
        L.append(
            f"| {LABEL[dj]} - {LABEL[aj]} | "
            + " | ".join(f"{per[b]:+.3f}" for b in INJECTED)
            + f" | {P[idx[dj]] - P[idx[aj]]:+.3f} | {fmt_ci(ci(diff))} |"
        )
    L.append("")
    out["injected"] = res


def stable(value):
    """Floats at ten significant digits, so the JSON report is the same file on every machine.

    The last digits of a float depend on the linear-algebra library of the machine.
    """
    if isinstance(value, dict):
        return {key: stable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [stable(item) for item in value]
    if isinstance(value, bool) or value is None or isinstance(value, (int, str)):
        return value
    number = float(value)
    return number if number != number or number in (float("inf"), float("-inf")) else float(f"{number:.10g}")


def main() -> None:
    rng = np.random.default_rng(common.SEED)
    data = pool_structure.load_verdicts()
    point, draws = calm_draws(calm_tables(data), rng)
    scores = common.load_scores()
    rows = human_agreement.accuracy_rows(scores)
    kappa, kappa_b, n_prompts = human_agreement.kappa_draws(rows, rng)
    _, gap_b = accuracy_and_pairs.accuracy_draws(rows)

    L = [
        "# Numbers of the paper",
        "",
        "Written by `analysis/paper_numbers.py` from `data/`, with no inference.",
        f"Seed {common.SEED}; {n_prompts} source prompts behind Accuracy; judges in the order "
        + ", ".join(LABEL[j] for j in JUDGES)
        + ".",
        "",
    ]
    out = {}
    prof = section_profile(L, out, kappa, kappa_b, gap_b, point, draws, rng)
    section_pairs(L, out, kappa, gap_b, prof, scores)
    section_gaps(L, out, point, draws)
    section_regression(L, out, scores)
    section_text(L, out, data, rows, point, prof, kappa)
    section_references(L, out, scores)
    section_injected(L, out, point, draws)
    common.write_report("paper_numbers.md", "\n".join(L) + "\n")
    (common.OUT_DIR / "paper_numbers.json").write_text(json.dumps(stable(out), indent=2) + "\n")


if __name__ == "__main__":
    main()
