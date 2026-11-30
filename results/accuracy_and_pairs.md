# Accuracy gap and matched pairs

## 1. The paradigm gap on Accuracy

Linearly weighted kappa against the reference of five annotators. The bootstrap resamples the
20 source prompts (10,000 resamples), with one draw for the six judges.

| judge | kappa_w |
|---|---|
| Mercury-2 | 0.269 |
| LLaDA-2.1-flash | 0.224 |
| DiffusionGemma | 0.316 |
| Claude-Haiku-4.5 | 0.302 |
| Nemotron-3-Super | 0.212 |
| Gemma-4-26B-A4B | 0.303 |

**diffusion - autoregressive (three against three)**: -0.003, 95% CI [-0.042, +0.045], 90% CI [-0.037, +0.037].  
Equivalence (TOST, alpha .05) holds only for a margin wider than 0.037; at a margin of .05 it holds.

**DiffusionGemma - Gemma-4-26B-A4B**: +0.013, 95% CI [-0.072, +0.099], 90% CI [-0.058, +0.085].  
Equivalence (TOST, alpha .05) holds only for a margin wider than 0.085; at a margin of .05 it does not hold.

## 2. The three matched pairs, diffusion minus autoregressive

Mean over the nine biases. The bootstrap resamples the items of each pool together (2,000 resamples).

This is the table of the gap by pair in the paper. The Robustness of an item is the mean over its
perturbed verdicts. Section 2 of `paper_numbers.md` tests the same gaps with the resamples of
Table 2, where each bias pools its verdicts, so a value there can differ in the third decimal.

| pair | Precision (d / AR) | gap | 95% CI | Robustness (d / AR) | gap | 95% CI |
|---|---|---|---|---|---|---|
| Mercury-2 - Claude-Haiku-4.5 | 0.931 / 0.807 | +0.124 | [+0.102, +0.144] | 0.868 / 0.741 | +0.127 | [+0.109, +0.144] |
| LLaDA-2.1-flash - Nemotron-3-Super | 0.910 / 0.901 | +0.009 | [-0.012, +0.030] | 0.852 / 0.840 | +0.012 | [-0.006, +0.029] |
| DiffusionGemma - Gemma-4-26B-A4B | 0.969 / 0.955 | +0.014 | [+0.001, +0.027] | 0.879 / 0.877 | +0.002 | [-0.009, +0.014] |
