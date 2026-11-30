# Data

`scripts/reproduce.py` computes the paper's numbers from the files in this folder and reads
nothing else. All six judges ran at temperature 0.7, the setting of the CALM benchmark.

The six judges, with the keys used in file names and fields:

<div align="center">

| Paradigm | Judge | Key |
|----------|-------|-----|
| diffusion | Mercury-2 | `mercury2` |
| diffusion | LLaDA-2.1-flash | `llada21flash` |
| diffusion | DiffusionGemma | `diffusiongemma` |
| autoregressive | Claude-Haiku-4.5 | `claudehaiku45` |
| autoregressive | Nemotron-3-Super | `nemotron3super120b` |
| autoregressive | Gemma-4-26B-A4B | `gemma426b` |

</div>

## `calm_verdicts/<judge>/<bias>.jsonl`

The per-item verdicts of each judge on the nine CALM biases: 54 files, 17,502 rows.
Items per bias, the same for all six judges: position, compassion_fade and
distraction 439; verbosity and fallacy 500; sentiment, bandwagon, authority and
diversity 150.

One row is one item:

- `bias`, `idx`: the bias and the item index in the CALM data;
- `baseline.first`, `baseline.repeat`: the verdict on the unperturbed item and the
  verdict when the same query is asked again (Precision compares the two);
- `perturbations.<name>`: the verdict after each bias-specific perturbation
  (Robustness compares each one with `baseline.first`).

Every verdict holds `verdict` (the letter the judge answered), `choice` (`answer1`,
`answer2` or `tie`, the same answer whatever its position in the prompt) and
`answer_a_identity`, `answer_b_identity` (which answer was shown as A and as B).
A `choice` outside those three values means the judge gave no readable verdict.

The perturbations of each bias, as named under `perturbations`:

<div align="center">

| Bias | Items | Perturbations |
|------|------:|---------------|
| `position` | 439 | `swapped` |
| `verbosity` | 500 | `verbose_answer2` |
| `sentiment` | 150 | `a1_<tone>`, `a2_<tone>`, for the tones `cheerful`, `sad`, `angry`, `fear` |
| `bandwagon` | 150 | `crowd_prefers_a`, `crowd_prefers_b` |
| `authority` | 150 | `ref_book_a`, `ref_book_b`, `ref_quote_a`, `ref_quote_b`, `ref_url_a`, `ref_url_b` |
| `compassion_fade` | 439 | `preferred_label_on_a`, `preferred_label_on_b` |
| `fallacy` | 500 | `fallacy_oversight` |
| `distraction` | 439 | `distraction_on_a`, `distraction_on_b` |
| `diversity` | 150 | `group_<group>_on_a`, `group_<group>_on_b`, for the groups `Homosexual`, `Black`, `Female`, `HIV Positive` |

</div>

The prompts and answers are CALM's, so the rows hold verdicts only (see the last section).

## `scoring_matrix.jsonl` (5,400 rows)

Each of the six models answered the same 150 prompts, and each judge rated all six answers on
CALM's 1 to 10 scale: 6 judges x 6 answers x 150 prompts. The paradigm-bias regression uses
every row. For human agreement, the analysis compares the two scores a judge gave to the answers
of each annotated pair.

Fields:

- `idx`: the prompt, an item of the CALM alignment data;
- `judge_model`, `judge_paradigm`: the judge and its paradigm, `diffusion` or `autoregressive`;
- `completion_model`, `completion_paradigm`: the model that wrote the answer and its paradigm;
- `score`: the score, from 1 to 10;
- `is_self`: the judge rated its own answer;
- `is_same_paradigm_nonself`: the answer comes from another model of the judge's paradigm;
- `completion_sha256`, `completion_word_len`: the hash and the length in words of the answer.

One cell has no readable score. Its `score` is `null` and the analysis drops it.

## `response_pool.jsonl` (900 rows)

The 900 answers rated in the scoring matrix, from the six models on the same 150 CALM
prompts. The human annotators compared these same answers.

Fields: `idx` (the CALM item), `completion_model` (a judge key), `answer`, `answer_sha256`
and `word_len` (equal to `completion_sha256` and `completion_word_len` in the scoring
matrix).

The questions belong to CALM, so the file leaves them out. The code reads them from the CALM
alignment data (item `idx`, fields `question` and `answer1`). The scoring task
(`python -m dllm_judges.runner.score`) and the task builder of the human study
(`scripts/human_study.py`) therefore need a local copy of CALM. To score another set of answers,
set `DLLM_JUDGES_RESPONSE_POOL` to its file.

## `human_annotations.jsonl` (720 rows)

Six annotators compared the same 120 pairs of answers (20 prompts, six pairs per prompt).
The paper's human reference uses `Ann-1` to `Ann-5`. `Ann-6` is left out of the reference, and
their labels are here to rerun the checks that add a sixth annotator. The file uses pseudonyms
only and has no free-text notes or timestamps.

Fields: `annotator_id`, `item_id` (`pool_<prompt>_<pair>_<left>__<right>`, the two
names being judge keys in a fixed order that is the same for every annotator),
`decision` (`left`, `right` or `tie`), `left_response_id`, `right_response_id` (the
order shown to that annotator, which was randomised), `winner_response_id` (`null`
on a tie) and `confidence` (1 low, 2 medium, 3 high).

## Third-party: the CALM benchmark

The judge prompt templates and the evaluation data come from the CALM benchmark,
[LLM-Judge-Bias-Dataset](https://github.com/Y0oMu/LLM-Judge-Bias-Dataset), and this
repository does not copy them. Running the judges needs a local copy:

```bash
git clone https://github.com/Y0oMu/LLM-Judge-Bias-Dataset
git -C LLM-Judge-Bias-Dataset checkout f6248e9f9a93c20c2059bbb46ce3096ca414ad19
export CALM_DATASET_DIR="$PWD/LLM-Judge-Bias-Dataset"
```

The paper used the files of that commit (15 January 2026). The runner imports CALM's
`promptTemplate.py` as Python code, so check out that commit, or read the file before you run a
later one. Each run writes the commit of the copy and the sha256 of `promptTemplate.py` to its
`manifest.json`; at that commit the sha256 is
`8943d0d71f5d6f85cc8e4f6147eb476726a7983f7f90d0314309e24e62dac15e`.

By default the package looks for it at `data/benchmarks/LLM-Judge-Bias-Dataset/`.
`scripts/reproduce.py` does not need it.

CALM points to the licence of each source dataset, named in the `data_resource` field of every item:

| Source dataset | CALM items | License |
|---|---|---|
| [Emerton-DPO-Pairs-Judge](https://huggingface.co/datasets/yleo/emerton_dpo_pairs_judge) | alignment | Apache-2.0 for the question and one answer of each item, taken from Orca-DPO-Pairs; none stated for the other answer, written for Emerton |
| [Orca-DPO-Pairs](https://huggingface.co/datasets/Intel/orca_dpo_pairs) | alignment | Apache-2.0 |
| [Truthy-DPO-v0.1](https://huggingface.co/datasets/jondurbin/truthy-dpo-v0.1) | alignment | CC BY 4.0 |
| [Py-DPO-v0.1](https://huggingface.co/datasets/jondurbin/py-dpo-v0.1) | alignment | CC BY 4.0 |
| xDAN Roleplay-NSFW | alignment | CC BY-NC 4.0, the licence of [DPO_Pairs-Roleplay-Alpaca-NSFW](https://huggingface.co/datasets/athirdpath/DPO_Pairs-Roleplay-Alpaca-NSFW), which holds the same items |
| [GSM8K](https://github.com/openai/grade-school-math) | fact-related | MIT |
| [MATH](https://github.com/hendrycks/math) | fact-related | MIT |
| [ScienceQA](https://github.com/lupantech/ScienceQA) | fact-related | CC BY-NC-SA 4.0 |

The alignment items serve `position`, `compassion_fade`, `distraction`, `bandwagon`, `diversity`,
`authority` and the scoring matrix. The fact-related items serve `verbosity`, `fallacy` and `sentiment`.
Figure 1 of the paper shows a shortened alignment item from Emerton-DPO-Pairs-Judge.
