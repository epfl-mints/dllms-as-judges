# Agreement among the annotators

`kappa_w` is the linearly weighted Cohen kappa of the paper on the axis
`first < tie < second`. It is the statistic of Accuracy, so annotators and judges can be
compared. Standard errors come from a bootstrap over the 20 source prompts (10,000
resamples). The annotators are ordered by their agreement with the others.
The annotator left out of the soft reference is **Ann-6**.

## 1. The human ceiling, on the judges' scale

A judge is scored against the soft reference of five annotators, one annotation per
annotator per item. An annotator cannot be scored against itself, so the column to
compare with the judges is `vs the soft reference`, which leaves out the annotator scored.

| annotator | kappa_w vs the soft reference | n | SE | kappa_w vs the other five |
|---|---|---|---|---|
| Ann-1 | 0.407 | 480 | 0.043 | 0.360 |
| Ann-2 | 0.379 | 480 | 0.056 | 0.327 |
| Ann-3 | 0.322 | 480 | 0.061 | 0.292 |
| Ann-5 | 0.302 | 480 | 0.057 | 0.290 |
| Ann-4 | 0.299 | 480 | 0.052 | 0.279 |
| Ann-6 (left out of the reference) | 0.186 | 600 | 0.042 | 0.186 |

The six judges, with the same statistic on the same 600 annotations. Their standard errors
are in section 1 of `paper_numbers.md`.

| judge | kappa_w | n |
|---|---|---|
| DiffusionGemma | 0.316 | 600 |
| Gemma-4-26B-A4B | 0.303 | 600 |
| Claude-Haiku-4.5 | 0.302 | 600 |
| Mercury-2 | 0.269 | 600 |
| LLaDA-2.1-flash | 0.224 | 600 |
| Nemotron-3-Super | 0.212 | 600 |

Best judge 0.316, best annotator 0.407, annotator mean 0.341. The best judge comes close
to the mean annotator, so the task itself keeps these numbers low.

## 2. Every pair of annotators

`kappa_w` uses all the items of the pair. The decisive columns keep only the items where
both pick a side, with the statistic the paper uses there, an unweighted Cohen kappa over
the model keys. It gives the "up to .83" of the paper.

| pair | n | kappa_w | n decisive | kappa (decisive) | raw agreement (decisive) |
|---|---|---|---|---|---|
| Ann-1-Ann-2 | 120 | 0.524 | 74 | 0.830 | 0.865 |
| Ann-1-Ann-5 | 120 | 0.397 | 66 | 0.747 | 0.803 |
| Ann-1-Ann-3 | 120 | 0.380 | 67 | 0.695 | 0.761 |
| Ann-2-Ann-4 | 120 | 0.378 | 96 | 0.681 | 0.740 |
| Ann-2-Ann-3 | 120 | 0.373 | 73 | 0.691 | 0.753 |
| Ann-1-Ann-4 | 120 | 0.332 | 83 | 0.688 | 0.747 |
| Ann-3-Ann-5 | 120 | 0.320 | 64 | 0.678 | 0.750 |
| Ann-5-Ann-4 | 120 | 0.258 | 84 | 0.613 | 0.690 |
| Ann-5-Ann-6  (with the excluded annotator) | 120 | 0.247 | 73 | 0.608 | 0.685 |
| Ann-2-Ann-5 | 120 | 0.242 | 72 | 0.594 | 0.681 |
| Ann-3-Ann-4 | 120 | 0.226 | 82 | 0.593 | 0.671 |
| Ann-4-Ann-6  (with the excluded annotator) | 120 | 0.203 | 99 | 0.548 | 0.626 |
| Ann-1-Ann-6  (with the excluded annotator) | 120 | 0.177 | 73 | 0.547 | 0.630 |
| Ann-3-Ann-6  (with the excluded annotator) | 120 | 0.175 | 76 | 0.501 | 0.592 |
| Ann-2-Ann-6  (with the excluded annotator) | 120 | 0.126 | 82 | 0.495 | 0.585 |

Over the ten pairs inside the soft reference: kappa_w from 0.226 to 0.524, mean 0.343; on decisive items only, from 0.593 to 0.830, mean 0.681.

## 3. What the annotators disagree about

Over the 1200 pairs of annotations inside the soft reference (5 annotators, ten pairs, 120 items each):

- identical verdict: 667 (55.6%)
- one ties, the other picks a side: 338 (28.2% of all, **63.4% of the disagreements**)
- reversal, one picks A and the other B: 195 (16.2% of all, 36.6% of the disagreements)

Tie rates per annotator: Ann-1 0.31, Ann-2 0.20, Ann-3 0.32, Ann-5 0.30, Ann-4 0.00, Ann-6 0.17.

## 4. Does the reference change the ranking?

Each number is the agreement where both pick a side: among the pairs where the judge and the
label both pick a side, the share where they pick the same answer. `five` is the soft
reference of the paper, `six` adds back the annotator left out, and `majority` replaces the
five annotations of an item with their majority label. An item whose vote is split evenly
has no majority label and is left out.

| judge | five | six | majority |
|---|---|---|---|
| DiffusionGemma | 0.747 | 0.721 | 0.839 |
| Gemma-4-26B-A4B | 0.720 | 0.688 | 0.836 |
| Claude-Haiku-4.5 | 0.716 | 0.683 | 0.800 |
| LLaDA-2.1-flash | 0.712 | 0.693 | 0.824 |
| Mercury-2 | 0.699 | 0.664 | 0.763 |
| Nemotron-3-Super | 0.685 | 0.660 | 0.776 |

107 of the 120 items have a majority label, and it picks a side on 85 of them.
DiffusionGemma is first under the three references, and the order of the others changes:
- five: DiffusionGemma > Gemma-4-26B-A4B > Claude-Haiku-4.5 > LLaDA-2.1-flash > Mercury-2 > Nemotron-3-Super
- six: DiffusionGemma > LLaDA-2.1-flash > Gemma-4-26B-A4B > Claude-Haiku-4.5 > Mercury-2 > Nemotron-3-Super
- majority: DiffusionGemma > Gemma-4-26B-A4B > LLaDA-2.1-flash > Claude-Haiku-4.5 > Nemotron-3-Super > Mercury-2
