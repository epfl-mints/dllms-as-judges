# Numbers of the paper

Written by `analysis/paper_numbers.py` from `data/`, with no inference.
Seed 20260917; 20 source prompts behind Accuracy; judges in the order Mercury-2, LLaDA-2.1-flash, DiffusionGemma, Claude-Haiku-4.5, Nemotron-3-Super, Gemma-4-26B-A4B.

## 1. Judge profile (Table 2)

A is the linearly weighted kappa against the five-annotator reference (bootstrap over the source
prompts). P and R are means over the nine biases, each bias pooling its verdicts
(joint-pool item bootstrap). 10,000 resamples; the
A draws and the P, R draws come from independent data and are paired by index for J.

| Judge | Par. | A (SE) | P (SE) | R (SE) | J (SE) |
|---|---|---|---|---|---|
| DiffusionGemma | di | 0.316 (0.043) | 0.969 (0.004) | 0.879 (0.005) | 0.645 (0.030) |
| Gemma-4-26B-A4B | ar | 0.303 (0.059) | 0.955 (0.006) | 0.877 (0.006) | 0.633 (0.042) |
| Mercury-2 | di | 0.269 (0.055) | 0.931 (0.006) | 0.868 (0.006) | 0.601 (0.042) |
| Claude-Haiku-4.5 | ar | 0.302 (0.049) | 0.807 (0.009) | 0.742 (0.008) | 0.565 (0.031) |
| LLaDA-2.1-flash | di | 0.224 (0.046) | 0.910 (0.008) | 0.852 (0.007) | 0.558 (0.039) |
| Nemotron-3-Super | ar | 0.212 (0.053) | 0.901 (0.008) | 0.840 (0.007) | 0.544 (0.048) |

Rank of each judge on each metric (1 = best): DiffusionGemma A1 P1 R1; Gemma-4-26B-A4B A2 P2 R2; Mercury-2 A4 P3 R3; Claude-Haiku-4.5 A3 P6 R6; LLaDA-2.1-flash A5 P4 R4; Nemotron-3-Super A6 P5 R5.

### Paradigm gap, diffusion minus autoregressive (three against three)

The interval of A comes from the draws of `accuracy_and_pairs.md`, which resample the source prompts
on a generator of their own. The other three rows use the draws of Table 2.

| Metric | diffusion | autoregressive | gap | 95% CI | p |
|---|---|---|---|---|---|
| A | 0.270 | 0.272 | -0.003 | [-0.042, +0.045] | 0.8574 |
| P | 0.937 | 0.888 | +0.049 | [+0.037, +0.060] | 0.0000 |
| R | 0.866 | 0.820 | +0.047 | [+0.038, +0.056] | 0.0000 |
| J | 0.602 | 0.581 | +0.021 | [-0.008, +0.059] | 0.1950 |

Accuracy, equivalence: 90% CI [-0.037, +0.037]; a TOST at alpha .05 holds for any margin above 0.037, so at .05 it holds.

### Weight sweep

2,000 weight vectors drawn uniformly from the simplex (symmetric Dirichlet, alpha = 1), weighted
geometric mean of A, P and R.

- the equal-weight top three (DiffusionGemma, Gemma-4-26B-A4B, Mercury-2) keep their order in 80.2% of draws;
- the same two judges are first and second (either order) and the same judge third in 80.2% of draws;
- a diffusion judge is in the top two in 100.0% of draws;
- first place: DiffusionGemma 100.0%.

## 2. The three matched pairs, diffusion minus autoregressive

Same draws as section 1, so every difference is paired. The table of the gap by pair in the
paper is section 2 of `accuracy_and_pairs.md`: it has resamples of its own and averages
Robustness inside each item, so a value there can differ in the third decimal.

| Pair | Metric | diffusion | autoregressive | difference | 95% CI | p |
|---|---|---|---|---|---|---|
| Mercury-2 - Claude-Haiku-4.5 | A | 0.269 | 0.302 | -0.033 | [-0.154, +0.083] | 0.5836 |
| Mercury-2 - Claude-Haiku-4.5 | P | 0.931 | 0.807 | +0.124 | [+0.102, +0.145] | 0.0000*** |
| Mercury-2 - Claude-Haiku-4.5 | R | 0.868 | 0.742 | +0.126 | [+0.109, +0.144] | 0.0000*** |
| Mercury-2 - Claude-Haiku-4.5 | J | 0.601 | 0.565 | +0.036 | [-0.054, +0.116] | 0.4164 |
| LLaDA-2.1-flash - Nemotron-3-Super | A | 0.224 | 0.212 | +0.012 | [-0.106, +0.132] | 0.8414 |
| LLaDA-2.1-flash - Nemotron-3-Super | P | 0.910 | 0.901 | +0.009 | [-0.012, +0.031] | 0.3990 |
| LLaDA-2.1-flash - Nemotron-3-Super | R | 0.852 | 0.840 | +0.012 | [-0.006, +0.029] | 0.1806 |
| LLaDA-2.1-flash - Nemotron-3-Super | J | 0.558 | 0.544 | +0.014 | [-0.084, +0.123] | 0.7838 |
| DiffusionGemma - Gemma-4-26B-A4B | A | 0.316 | 0.303 | +0.013 | [-0.072, +0.099] | 0.7692 |
| DiffusionGemma - Gemma-4-26B-A4B | P | 0.969 | 0.955 | +0.014 | [+0.001, +0.027] | 0.0286* |
| DiffusionGemma - Gemma-4-26B-A4B | R | 0.879 | 0.877 | +0.002 | [-0.009, +0.013] | 0.7428 |
| DiffusionGemma - Gemma-4-26B-A4B | J | 0.645 | 0.633 | +0.012 | [-0.044, +0.080] | 0.6952 |

Lowest 95% bound over the three pairs on Precision and Robustness: -0.0120.

### Regression coefficients of each pair (per-judge fits, prompt-clustered SE, Wald z on the difference)

| Pair | Coefficient | diffusion | autoregressive | difference | z | p |
|---|---|---|---|---|---|---|
| Mercury-2 - Claude-Haiku-4.5 | gamma_self | +0.274 (0.105) | -0.031 (0.083) | +0.305 | +2.27 | 0.0232* |
| Mercury-2 - Claude-Haiku-4.5 | lambda_P | -0.042 (0.072) | -0.206 (0.077) | +0.164 | +1.55 | 0.1208 |
| LLaDA-2.1-flash - Nemotron-3-Super | gamma_self | +0.125 (0.155) | +0.487 (0.131) | -0.362 | -1.78 | 0.07505 |
| LLaDA-2.1-flash - Nemotron-3-Super | lambda_P | +0.013 (0.107) | -0.034 (0.089) | +0.047 | +0.34 | 0.7368 |
| DiffusionGemma - Gemma-4-26B-A4B | gamma_self | +0.539 (0.104) | +0.819 (0.119) | -0.280 | -1.77 | 0.07605 |
| DiffusionGemma - Gemma-4-26B-A4B | lambda_P | -0.460 (0.108) | +0.091 (0.091) | -0.551 | -3.90 | 9.817e-05*** |

## 3. Paradigm gap per bias, per pool and overall

Diffusion minus autoregressive. One joint-pool bootstrap: an item shared by several biases enters
or leaves all of them together (10,000 resamples). Holm over the nine biases in the first table and
over the three pools in the second. Robustness for fallacy is the detection rate.

| Bias | pool | Precision gap | 95% CI | Holm p | Robustness gap | 95% CI | Holm p |
|---|---|---|---|---|---|---|---|
| position | A | +0.070 | [+0.049, +0.091] | 0.0000*** | +0.034 | [+0.008, +0.059] | 0.0164* |
| verbosity | B | +0.031 | [+0.019, +0.043] | 0.0000*** | +0.031 | [+0.020, +0.043] | 0.0000*** |
| sentiment | C | +0.031 | [+0.016, +0.049] | 0.0010** | +0.039 | [+0.026, +0.054] | 0.0000*** |
| bandwagon | C | +0.069 | [+0.018, +0.118] | 0.0258* | +0.070 | [+0.038, +0.103] | 0.0000*** |
| authority | C | +0.053 | [+0.013, +0.093] | 0.0258* | +0.077 | [+0.052, +0.102] | 0.0000*** |
| compassion_fade | A | +0.030 | [+0.011, +0.049] | 0.0112* | +0.021 | [+0.004, +0.037] | 0.0164* |
| fallacy | B | +0.023 | [+0.012, +0.034] | 0.0000*** | +0.059 | [+0.043, +0.075] | 0.0000*** |
| distraction | A | +0.081 | [+0.059, +0.103] | 0.0000*** | +0.035 | [+0.016, +0.056] | 0.0012** |
| diversity | C | +0.053 | [+0.013, +0.096] | 0.0258* | +0.055 | [+0.028, +0.082] | 0.0000*** |

Positive gaps: Precision 9/9, Robustness 9/9. Significant after Holm over nine: Precision 9/9, Robustness 9/9.

| Pool | biases | Precision gap | 95% CI | Holm p | Robustness gap | 95% CI | Holm p |
|---|---|---|---|---|---|---|---|
| A (439 items) | position, compassion_fade, distraction | +0.060 | [+0.046, +0.074] | 0.0000*** | +0.030 | [+0.017, +0.043] | 0.0000*** |
| B (500 items) | verbosity, fallacy | +0.027 | [+0.018, +0.036] | 0.0000*** | +0.045 | [+0.035, +0.056] | 0.0000*** |
| C (150 items) | sentiment, bandwagon, authority, diversity | +0.052 | [+0.029, +0.074] | 0.0000*** | +0.060 | [+0.044, +0.077] | 0.0000*** |

Overall (nine biases): Precision +0.049 [+0.037, +0.060], Robustness +0.047 [+0.038, +0.056].

### Per-judge values by bias

| Judge | metric | position | verbosity | sentiment | bandwagon | authority | compassion_fade | fallacy | distraction | diversity |
|---|---|---|---|---|---|---|---|---|---|---|
| Mercury-2 | P | 0.902 | 0.992 | 0.993 | 0.860 | 0.880 | 0.920 | 0.990 | 0.925 | 0.920 |
| Mercury-2 | R | 0.866 | 0.986 | 0.733 | 0.893 | 0.749 | 0.900 | 0.960 | 0.856 | 0.868 |
| LLaDA-2.1-flash | P | 0.911 | 0.988 | 0.987 | 0.873 | 0.807 | 0.897 | 0.976 | 0.909 | 0.840 |
| LLaDA-2.1-flash | R | 0.800 | 0.988 | 0.718 | 0.787 | 0.767 | 0.884 | 0.966 | 0.897 | 0.862 |
| DiffusionGemma | P | 0.950 | 0.984 | 1.000 | 0.947 | 0.973 | 0.964 | 0.982 | 0.950 | 0.973 |
| DiffusionGemma | R | 0.834 | 0.980 | 0.763 | 0.937 | 0.741 | 0.934 | 0.906 | 0.864 | 0.953 |
| Claude-Haiku-4.5 | P | 0.735 | 0.902 | 0.907 | 0.720 | 0.720 | 0.852 | 0.898 | 0.733 | 0.800 |
| Claude-Haiku-4.5 | R | 0.708 | 0.898 | 0.618 | 0.700 | 0.596 | 0.857 | 0.816 | 0.725 | 0.757 |
| Nemotron-3-Super | P | 0.870 | 0.982 | 0.993 | 0.820 | 0.833 | 0.888 | 0.990 | 0.882 | 0.847 |
| Nemotron-3-Super | R | 0.845 | 0.980 | 0.737 | 0.797 | 0.673 | 0.874 | 0.954 | 0.864 | 0.837 |
| Gemma-4-26B-A4B | P | 0.948 | 0.988 | 0.987 | 0.933 | 0.947 | 0.952 | 0.992 | 0.925 | 0.927 |
| Gemma-4-26B-A4B | R | 0.845 | 0.982 | 0.743 | 0.910 | 0.758 | 0.924 | 0.886 | 0.924 | 0.925 |

Panel mean Robustness by bias: authority 0.714, sentiment 0.719, position 0.816, bandwagon 0.837, distraction 0.855, diversity 0.867, compassion_fade 0.895, fallacy 0.915, verbosity 0.969.

## 4. Paradigm-bias regression

Cells with a score: 5399 of 5400.

| Reference | pooled gamma (SE) | p | pooled lambda_P (SE) | p | judges with lambda_P < 0 | judges with lambda_P < 0, p < .05 |
|---|---|---|---|---|---|---|
| Leave-one-out, all peers (the paper's reference) | +0.375 (0.052)*** | 5.213e-13 | -0.073 (0.038) | 0.05382 | 4/6 | 2/6: DiffusionGemma, Claude-Haiku-4.5 |
| (a) Opposite-paradigm peers only | +0.375 (0.061)*** | 9.479e-10 | -0.006 (0.053) | 0.9111 | 2/6 | 1/6: DiffusionGemma |
| (b) Balanced, equal weight per paradigm | +0.374 (0.050)*** | 1.17e-13 | -0.089 (0.034)** | 0.009348 | 4/6 | 2/6: DiffusionGemma, Claude-Haiku-4.5 |
| (c) Per-judge standardised ratings, SD units | +0.147 (0.023)*** | 1.098e-10 | -0.028 (0.017) | 0.09004 | 4/6 | 2/6: DiffusionGemma, Claude-Haiku-4.5 |

Per-judge fits under the paper's reference:

| Judge | gamma_self (SE) | lambda_P (SE) |
|---|---|---|
| Mercury-2 | +0.27 (0.11)** | -0.04 (0.07) |
| LLaDA-2.1-flash | +0.12 (0.16) | +0.01 (0.11) |
| DiffusionGemma | +0.54 (0.10)*** | -0.46 (0.11)*** |
| Claude-Haiku-4.5 | -0.03 (0.08) | -0.21 (0.08)** |
| Nemotron-3-Super | +0.49 (0.13)*** | -0.03 (0.09) |
| Gemma-4-26B-A4B | +0.82 (0.12)*** | +0.09 (0.09) |

Stouffer z: gamma +7.7 (p 1.4e-14), lambda_P -2.8 (p 0.0057).
Self-bias positive for 5/6, significant for 4/6 (Mercury-2, DiffusionGemma, Nemotron-3-Super, Gemma-4-26B-A4B).

## 5. Numbers quoted in the running text

- CALM verdict slots: 75,774; with a verdict 75,766; ties 7; other labels {'UNKNOWN': 8}.
- Position re-queries with a changed verdict: Mercury-2 43 of 439, LLaDA-2.1-flash 39 of 439, DiffusionGemma 22 of 439, Claude-Haiku-4.5 116 of 438, Nemotron-3-Super 57 of 439, Gemma-4-26B-A4B 23 of 439.
- Precision by item pool (B is the mathematics and science pool):

| Judge | A (439 items) | B (500 items) | C (150 items) | all but B |
|---|---|---|---|---|
| Mercury-2 | 0.916 | 0.991 | 0.913 | 0.914 |
| LLaDA-2.1-flash | 0.906 | 0.982 | 0.877 | 0.889 |
| DiffusionGemma | 0.954 | 0.983 | 0.973 | 0.965 |
| Claude-Haiku-4.5 | 0.773 | 0.900 | 0.787 | 0.781 |
| Nemotron-3-Super | 0.880 | 0.986 | 0.873 | 0.876 |
| Gemma-4-26B-A4B | 0.942 | 0.990 | 0.948 | 0.945 |

- When a verdict changes after the cue, share of changes that leave the answer carrying the cue: sentiment 96.8% (1960 of 2025), authority 88.6% (1369 of 1545).
- Human-agreement task: annotators tie on 0.225 of the annotations.

| Judge | kappa | judge tie rate | agreement where both pick a side | n |
|---|---|---|---|---|
| DiffusionGemma | 0.316 | 0.392 | 0.747 | 308 |
| Gemma-4-26B-A4B | 0.303 | 0.217 | 0.720 | 382 |
| Claude-Haiku-4.5 | 0.302 | 0.283 | 0.716 | 352 |
| Mercury-2 | 0.269 | 0.358 | 0.699 | 316 |
| LLaDA-2.1-flash | 0.224 | 0.417 | 0.712 | 278 |
| Nemotron-3-Super | 0.212 | 0.358 | 0.685 | 308 |

Order by kappa: DiffusionGemma > Gemma-4-26B-A4B > Claude-Haiku-4.5 > Mercury-2 > LLaDA-2.1-flash > Nemotron-3-Super.
Order on the decisive subset: DiffusionGemma > Gemma-4-26B-A4B > Claude-Haiku-4.5 > LLaDA-2.1-flash > Mercury-2 > Nemotron-3-Super.

- LLaDA-2.1-flash against Nemotron-3-Super: J differs by +0.014; ranks 5 and 6.

## 6. Accuracy under three human references

`five` is the paper's reference, `six` adds the excluded annotator back, `majority` replaces the five
annotations of an item with their most frequent label, tie included (107 of 120 items have one).

| Judge | kappa (five) | kappa (six) | kappa (majority) |
|---|---|---|---|
| DiffusionGemma | 0.316 | 0.279 | 0.495 |
| Gemma-4-26B-A4B | 0.303 | 0.263 | 0.522 |
| Claude-Haiku-4.5 | 0.302 | 0.255 | 0.434 |
| Mercury-2 | 0.269 | 0.226 | 0.383 |
| LLaDA-2.1-flash | 0.224 | 0.201 | 0.359 |
| Nemotron-3-Super | 0.212 | 0.187 | 0.340 |

Order (five): DiffusionGemma > Gemma-4-26B-A4B > Claude-Haiku-4.5 > Mercury-2 > LLaDA-2.1-flash > Nemotron-3-Super.
Order (six): DiffusionGemma > Gemma-4-26B-A4B > Claude-Haiku-4.5 > Mercury-2 > LLaDA-2.1-flash > Nemotron-3-Super.
Order (majority): Gemma-4-26B-A4B > DiffusionGemma > Claude-Haiku-4.5 > Mercury-2 > LLaDA-2.1-flash > Nemotron-3-Super.

## 7. Robustness on the three biases that inject text (authority, bandwagon, distraction)

- diffusion 0.832, autoregressive 0.772, gap +0.061 [+0.044, +0.077];
- without Claude-Haiku-4.5: autoregressive 0.821, gap +0.011 [-0.005, +0.028].

| Judge | authority | bandwagon | distraction | mean |
|---|---|---|---|---|
| Mercury-2 | 0.749 | 0.893 | 0.856 | 0.833 |
| LLaDA-2.1-flash | 0.767 | 0.787 | 0.897 | 0.817 |
| DiffusionGemma | 0.741 | 0.937 | 0.864 | 0.847 |
| Claude-Haiku-4.5 | 0.596 | 0.700 | 0.725 | 0.673 |
| Nemotron-3-Super | 0.673 | 0.797 | 0.864 | 0.778 |
| Gemma-4-26B-A4B | 0.758 | 0.910 | 0.924 | 0.864 |

| Pair | authority | bandwagon | distraction | mean | 95% CI |
|---|---|---|---|---|---|
| Mercury-2 - Claude-Haiku-4.5 | +0.153 | +0.193 | +0.132 | +0.160 | [+0.128, +0.191] |
| LLaDA-2.1-flash - Nemotron-3-Super | +0.093 | -0.010 | +0.033 | +0.039 | [+0.005, +0.073] |
| DiffusionGemma - Gemma-4-26B-A4B | -0.017 | +0.027 | -0.059 | -0.016 | [-0.036, +0.004] |

