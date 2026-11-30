# Item pools behind the nine biases

## 1. Which biases share an item pool, and do they share the prompt?

- **Pool A (439 items)**: position, compassion_fade, distraction, with the same item ids (439 items).
- **Pool B (500 items)**: verbosity, fallacy, with the same item ids (500 items).
- **Pool C (150 items)**: sentiment, bandwagon, authority, diversity, with the same item ids (150 items).

The same ids do not make the unperturbed prompt the same. If the prompt is the same, a judge's
`baseline.first` verdicts agree across two biases of the pool as often as the judge agrees
with itself on a repeat, which is Precision. Below, `P` is the judge's Precision inside the pool
and `cross` the agreement of its first verdicts between two biases of the pool.

| judge | A (439 items) P / cross | B (500 items) P / cross | C (150 items) P / cross |
|---|---|---|---|
| mercury2 | 0.916 / 0.923 | 0.991 / 0.994 | 0.913 / 0.777 |
| llada21flash | 0.906 / 0.906 | 0.982 / 0.978 | 0.877 / 0.811 |
| diffusiongemma | 0.954 / 0.957 | 0.983 / 0.980 | 0.973 / 0.854 |
| claudehaiku45 | 0.773 / 0.729 | 0.900 / 0.916 | 0.787 / 0.653 |
| nemotron3super120b | 0.880 / 0.879 | 0.986 / 0.982 | 0.873 / 0.763 |
| gemma426b | 0.942 / 0.948 | 0.990 / 0.994 | 0.948 / 0.837 |

- Pool A (439 items): mean cross - P = -0.005 over the six judges, so these biases share **the same prompt** and repeat one measurement.
- Pool B (500 items): mean cross - P = +0.002 over the six judges, so these biases share **the same prompt** and repeat one measurement.
- Pool C (150 items): mean cross - P = -0.113 over the six judges, far below Precision, so these biases share the items but **not the unperturbed prompt**.

Pools A and B cover five of the nine biases and hold two independent Precision measurements.
Pool C shares items but not prompts, so its four biases are correlated through the items.
The nine tests, one per bias, are therefore not independent.

## 2. The paradigm gap tested once per pool

One test per pool instead of one per bias. The bootstrap resamples the items of a pool together,
so an item shared by three biases enters or leaves all three at once (10,000 resamples, seed
20260917). Each draw averages every bias of the pool. Holm correction over the three pools.

The paper prints these gaps with the intervals of section 3 of `paper_numbers.md`, from the
resamples of Table 2. This section draws its own, so a bound can differ in the third decimal.

### Precision

| pool | items | diffusion - AR | 95% CI | p | Holm |
|---|---|---|---|---|---|
| A (439 items) | 439 | +0.060 | [+0.046, +0.074] | 0.0000 | 0.0000 * |
| B (500 items) | 500 | +0.027 | [+0.018, +0.036] | 0.0000 | 0.0000 * |
| C (150 items) | 150 | +0.052 | [+0.029, +0.074] | 0.0000 | 0.0000 * |

Significant after Holm: 3/3.

### Robustness

| pool | items | diffusion - AR | 95% CI | p | Holm |
|---|---|---|---|---|---|
| A (439 items) | 439 | +0.030 | [+0.017, +0.044] | 0.0000 | 0.0000 * |
| B (500 items) | 500 | +0.045 | [+0.034, +0.056] | 0.0000 | 0.0000 * |
| C (150 items) | 150 | +0.060 | [+0.044, +0.077] | 0.0000 | 0.0000 * |

Significant after Holm: 3/3.

## 3. The gap with each judge left out

Each of the six judges is left out in turn, with the same bootstrap over the pools. The side of
the judge left out is then a mean of two judges. The gap is averaged over the nine biases, as
in the paper.

| excluded | Precision gap | 95% CI | Robustness gap | 95% CI |
|---|---|---|---|---|
| none | +0.049 | [+0.038, +0.060] | +0.047 | [+0.037, +0.056] |
| mercury2 | +0.052 | [+0.039, +0.065] | +0.046 | [+0.036, +0.056] |
| llada21flash | +0.063 | [+0.052, +0.073] | +0.054 | [+0.045, +0.063] |
| diffusiongemma | +0.033 | [+0.020, +0.046] | +0.040 | [+0.030, +0.052] |
| claudehaiku45 | +0.009 | [-0.002, +0.021] | +0.008 | [-0.001, +0.017] |
| nemotron3super120b | +0.055 | [+0.043, +0.068] | +0.057 | [+0.047, +0.067] |
| gemma426b | +0.083 | [+0.069, +0.097] | +0.076 | [+0.064, +0.087] |

This table uses 2,000 resamples, because it computes the statistic six more times. The paper
prints the row without claudehaiku45. With no judge left out it prints the intervals of section 3
of `paper_numbers.md`, which can differ from the first row in the third decimal.

