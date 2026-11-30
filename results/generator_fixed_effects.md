# Paradigm-bias regression with generator and judge fixed effects

Cells without a score, dropped: [(142, 'llada21flash', 'llada21flash')].

Scores in the fit: 5399. Standard errors are clustered on the prompt, as in the main fit.

| Design | gamma_self (SE) | p | lambda_P (SE) | p | R2 |
|---|---|---|---|---|---|
| design of the paper | +0.375 (0.052) | 0.0000 | -0.073 (0.038) | 0.0538 | 0.509 |
| with generator fixed effects | +0.375 (0.052) | 0.0000 | -0.073 (0.038) | 0.0539 | 0.510 |
| with generator and judge fixed effects | +0.377 (0.052) | 0.0000 | -0.073 (0.038) | 0.0540 | 0.637 |
| with generator and judge fixed effects, without the mean score of the other judges | +0.318 (0.044) | 0.0000 | -0.062 (0.032) | 0.0539 | 0.144 |
