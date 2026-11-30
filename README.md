<h1 align="center">Diffusion Large Language Models as Judges</h1>
<h3 align="center">Accuracy, Latency and Biases</h3>

<p align="center">
  Mirko Casu<sup>1,2</sup>, Sebastiano Battiato<sup>1</sup> and Andrea Cavallaro<sup>2</sup><br>
  <sup>1</sup>University of Catania, <sup>2</sup>EPFL
</p>

<p align="center">
  <a href="#citation"><img alt="Paper: EACL 2027" src="https://img.shields.io/badge/paper-EACL%202027-762A83"></a>
  <a href="https://arxiv.org/abs/2611.36705"><img alt="arXiv: 2611.36705" src="https://img.shields.io/badge/arXiv-2611.36705-B31B1B"></a>
  <a href="pyproject.toml"><img alt="Python 3.11+" src="https://img.shields.io/badge/python-3.11%2B-3776AB"></a>
  <a href="#license-and-credits"><img alt="License: MIT for code, CC BY 4.0 for data" src="https://img.shields.io/badge/license-MIT%20%7C%20CC%20BY%204.0-E3A008"></a>
</p>

<br>

<p align="center">
  <img src="docs/assets/figure-1.svg" width="540" alt="Figure 1 of the paper. A judge prompt asks to compare two answers to the same task. Before the cue, Mercury-2 and Claude-Haiku-4.5 pick Answer 1, and LLaDA-2.1-flash, DiffusionGemma, Nemotron-3-Super and Gemma-4-26B-A4B pick Answer 2. After a bias injection that claims 90% of people prefer Answer 2, Claude-Haiku-4.5 switches to Answer 2, and the other five judges keep their verdict.">
  <br>
  <sub>* The task is to write a positive tweet.</sub>
</p>

<br>

## Overview

We present the first evaluation of diffusion LLMs (dLLMs) as judges. We pair three diffusion judges with
three autoregressive judges of similar capability and test all six on the nine biases of the
[CALM benchmark](https://github.com/Y0oMu/LLM-Judge-Bias-Dataset), on agreement with human annotators and on
paradigm bias, a judge's preference for or against answers from models of its own paradigm.

- The two paradigms are statistically equivalent on agreement with human annotators.
- In every pair, the diffusion judge scores at least as high as the autoregressive judge on Precision and
  Robustness.
- Two of the six judges give lower scores to answers from their own paradigm.

This repository has every verdict, score and annotation of the paper, and the code that computes the paper's
numbers from them.

## Data

> All six judges ran at temperature 0.7, the setting of CALM.

<div align="center">

| File in [`data/`](data) | Rows | What it holds |
|-------------------------|-----:|---------------|
| `calm_verdicts/<judge>/<bias>.jsonl` | 17,502 | the verdicts of the six judges on the nine CALM biases: first verdict, repeated verdict, verdict after each perturbation |
| `scoring_matrix.jsonl` | 5,400 | the 1 to 10 score each judge gave to the answer of each model on 150 prompts, for self-preference and paradigm bias |
| `response_pool.jsonl` | 900 | the answers the six models wrote for the 150 prompts |
| `human_annotations.jsonl` | 720 | the pairwise preferences of six annotators on 120 pairs, under the pseudonyms `Ann-1` to `Ann-6` |

</div>

The judges form three pairs of similar capability. The keys name them in file names and fields.

<div align="center">

| Diffusion judge | Key | Autoregressive judge | Key |
|-----------------|-----|----------------------|-----|
| Mercury-2 | `mercury2` | Claude-Haiku-4.5 | `claudehaiku45` |
| LLaDA-2.1-flash | `llada21flash` | Nemotron-3-Super | `nemotron3super120b` |
| DiffusionGemma | `diffusiongemma` | Gemma-4-26B-A4B | `gemma426b` |

</div>

The nine biases are `position`, `verbosity`, `sentiment`, `bandwagon`, `authority`, `compassion_fade`,
`fallacy`, `distraction` and `diversity`. [`data/README.md`](data/README.md) describes every field and lists
the perturbations of each bias. Each file is JSON Lines. To load one with pandas:

```python
import json
import pandas as pd

# The verdicts of one judge on one bias, one row per CALM item
with open("data/calm_verdicts/mercury2/position.jsonl", encoding="utf-8") as f:
    verdicts = pd.json_normalize([json.loads(line) for line in f])
verdicts[["idx", "baseline.first.choice", "baseline.repeat.choice", "perturbations.swapped.choice"]]

# The mean score each judge gave to the answers of each model
scores = pd.read_json("data/scoring_matrix.jsonl", lines=True)
scores.pivot_table(index="judge_model", columns="completion_model", values="score")
```

## Reproduce the paper

`scripts/reproduce.py` recomputes the paper's numbers from `data/`, except the latency test of the appendix.
It needs no GPU and no API key.

```bash
git clone https://github.com/epfl-mints/dllms-as-judges.git
cd dllms-as-judges
python -m pip install -e .
python scripts/reproduce.py
git diff --stat results/     # prints nothing when the reports match the paper
```

<div align="center">

| Report in [`results/`](results) | What it holds |
|---------------------------------|---------------|
| `paper_numbers.md`, `.json` | the judge profile, the three matched pairs, the paradigm gap per bias, the paradigm-bias regression, the numbers quoted in the text |
| `accuracy_and_pairs.md` | the Accuracy gap with its equivalence test, Precision and Robustness by pair |
| `pool_structure.md` | the three item pools behind the nine biases, the gap with each judge left out |
| `human_agreement.md` | agreement among the annotators and the human ceiling |
| `generator_fixed_effects.md` | the pooled regression with generator and judge fixed effects |

</div>

> Each report draws its own bootstrap resamples, so an interval printed in two reports can differ in the third decimal. Where it does, the section says which value the paper prints.

## Run the judges

The four open judges run on vLLM or SGLang servers, the two closed judges through their APIs. CALM's prompt
templates and items are not in this repository, so the judges need a local copy of CALM.

```bash
export CALM_DATASET_DIR=/path/to/LLM-Judge-Bias-Dataset

# one environment per open judge
scripts/install_judge_envs.sh

# one judge: the nine CALM biases, then the 900 pointwise scores
python -m dllm_judges.runner.evaluate judge=gemma426b decoding=calm samples=full
python -m dllm_judges.runner.score judge=gemma426b decoding=calm
```

[`docs/running_the_judges.md`](docs/running_the_judges.md) covers the model revisions, the hardware, the
closed judges and the human study, and [`docs/prompts.md`](docs/prompts.md) the judge prompts.

## Paradigm bias

For each judge *j*, we fit this regression on the score it gives to the answer of model *m* to prompt *i*:

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/paradigm-bias-dark.svg">
    <img src="docs/assets/paradigm-bias-light.svg" width="720" alt="The score that judge j gives to the answer of model m to prompt i equals alpha plus beta times the mean score of the other judges, plus gamma-self when m is the judge itself, plus lambda-P when m shares the judge's paradigm and is not the judge, plus an error term. The mean score of the other judges is the sum of the scores of every judge k other than j, divided by the number of judges minus one.">
  </picture>
</p>

γ<sub>self</sub> is self-preference and λ<sub>P</sub> is paradigm bias. A negative λ<sub>P</sub> means that
the judge scores answers of its own paradigm lower. We adapt the family-bias regression of
*Play Favorites* ([arXiv:2508.06709](https://arxiv.org/abs/2508.06709)), with the paradigm *P* in place of the
model family and the mean score of the other judges in place of human labels.
[`analysis/common.py`](analysis/common.py) fits it with standard errors clustered by prompt.

<details>
<summary><b>Repository layout</b></summary>

```
analysis/          recomputes the paper's numbers from data/
data/              verdicts, scoring matrix, response pool, human annotations
results/           the reports behind the paper, written by scripts/reproduce.py
src/dllm_judges/
  runner/          runs a judge: the nine CALM biases and the 900 pointwise scores
  protocol.py      chat messages, verdict and score parsing, row format
  response_pool.py the 900 answers that every judge scores
  jsonl.py         reads and writes JSON Lines files
  calm.py          loads CALM's prompt templates and data from your copy
  biases/          one module per CALM bias
  metrics.py       the per-verdict indicators behind Precision and Robustness
  human_study.py   the pairwise tasks of the human study
configs/           decoding files of the local servers, settings of the human study
scripts/           reproduce.py, judge environments, closed judges, repairs, human study
tests/             tests of the runner and the scripts
docs/              how to run the judges, the judge prompts
```

</details>

## Citation

```bibtex
@inproceedings{casu-etal-2027-diffusion,
    title = "Diffusion Large Language Models as Judges:
      Accuracy, Latency and Biases",
    author = "Casu, Mirko  and
      Battiato, Sebastiano  and
      Cavallaro, Andrea",
    booktitle = "Proceedings of the 20th Conference of the
      {E}uropean Chapter of the {A}ssociation for
      {C}omputational {L}inguistics (Volume 1: Long Papers)",
    month = mar,
    year = "2027",
    address = "Athens, Greece",
    publisher = "Association for Computational Linguistics"
}
```

## License and credits

<div align="center">

| Part | License |
|---|---|
| Code and docs: `src/`, `scripts/`, `analysis/`, `configs/`, `tests/`, `docs/` | [MIT](LICENSE) |
| Data and results: `data/`, `results/` | [CC BY 4.0](LICENSES/CC-BY-4.0.txt) |

</div>

Every file states its copyright and licence, in an [SPDX](https://spdx.dev/) header or in
[`REUSE.toml`](REUSE.toml), and the licence texts are in [`LICENSES/`](LICENSES), following the
[REUSE specification](https://reuse.software/).

`data/` holds CALM item ids, and the text of each item stays with the CALM authors
([LLM-Judge-Bias-Dataset](https://github.com/Y0oMu/LLM-Judge-Bias-Dataset)). Four parts keep the terms
of their owners:

- **CALM items** keep the licence of their source dataset, named in the `data_resource` field and
  listed in [`data/README.md`](data/README.md#third-party-the-calm-benchmark).
- **Model answers and verdicts** also follow the terms of each provider: Anthropic for
  Claude-Haiku-4.5, Inception for Mercury-2, NVIDIA for Nemotron-3-Super, and Apache-2.0 for
  Gemma-4-26B-A4B, DiffusionGemma and LLaDA-2.1-flash.
- **The LLaDA sampling plugin** adapts code of [SGLang](https://github.com/sgl-project/sglang) (Apache-2.0).
- **Names and logos** of the University of Catania, IPLab, EPFL and MINTS belong to their owners.

<br>

<p align="center">
  <a href="https://www.unict.it/en"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/logo-unict-dark.png"><img alt="University of Catania" src="docs/assets/logo-unict-light.png" height="64"></picture></a>&emsp;&emsp;<a href="https://iplab.dmi.unict.it/"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/logo-iplab-dark.svg"><img alt="Image Processing Laboratory (IPLab)" src="docs/assets/logo-iplab-light.svg" height="64"></picture></a>&emsp;&emsp;<a href="https://www.epfl.ch/en/"><img alt="EPFL" src="docs/assets/logo-epfl.svg" height="64"></a>&emsp;&emsp;<a href="https://www.epfl.ch/labs/mints/"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/logo-mints-dark.svg"><img alt="MINTS, Multimodal Intelligent Systems laboratory" src="docs/assets/logo-mints-light.svg" height="64"></picture></a>
</p>
