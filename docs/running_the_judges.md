# Run the judges

The verdicts and scores in `data/` come from the commands on this page. Recomputing the paper's
numbers needs none of them, because `scripts/reproduce.py` reads only `data/` and needs no GPU,
no API key and no copy of CALM.

Every judge runs at temperature 0.7 with no other sampling setting changed, under the decoding
name `calm`. Run all commands from the repository root.

The judge prompts and corpora come from the CALM benchmark, which this repository does not copy.
Set `CALM_DATASET_DIR` to a local copy of
[LLM-Judge-Bias-Dataset](https://github.com/Y0oMu/LLM-Judge-Bias-Dataset) (see
[`data/README.md`](../data/README.md)). [`prompts.md`](prompts.md) describes the prompts.

## What you need

<div align="center">

| Judge | Runs on | Needs |
|-------|---------|-------|
| `gemma426b` | vLLM 0.29.0, one GPU | `google/gemma-4-26B-A4B-it` at revision `4d7ae4984b7db7de8f8457170b3f1a419ee76d52` |
| `diffusiongemma` | vLLM 0.29.0, one GPU | `google/diffusiongemma-26B-A4B-it` at revision `f7f5b7f5fa82ffc52addd066915886d497f5517b` |
| `nemotron3super120b` | vLLM 0.29.0, four GPUs | `nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16` at revision `2dc98e2afe4face0e4ce40972a915c45368bd34a` |
| `llada21flash` | SGLang 0.5.19 with the sampling plugin, four GPUs | `inclusionAI/LLaDA2.1-flash` at revision `2bf95e86ade33c1adb5c1e223b7db2a76dc3bdd6` |
| `claudehaiku45` | API | `OPENROUTER_API_KEY` for the runner, `ANTHROPIC_API_KEY` for `scripts/run_haiku_batch.py` |
| `mercury2` | API | `MERCURY_API_KEY` |

</div>

The four open judges ran with the official weights in BF16 on a Linux machine with four NVIDIA
RTX PRO 6000 Blackwell GPUs (96 GB each). The code reads API keys only from the
environment.

A run reads and writes everything under one work folder. It is `work/` in the repository unless
`DLLM_JUDGES_WORK_DIR` names another one.

- `work/models/<folder>` holds the model weights. Download each model at the revision above into
  a folder named after its repository: `work/models/gemma-4-26B-A4B-it`,
  `work/models/diffusiongemma-26B-A4B-it`, `work/models/NVIDIA-Nemotron-3-Super-120B-A12B-BF16`
  and `work/models/LLaDA2.1-flash`.
- `work/envs/<judge>` holds one Python environment per open judge, with its inference server.
  `scripts/install_judge_envs.sh` creates them with `uv` and copies the sampling plugin of LLaDA
  into the SGLang environment.
- `work/runs` holds the run folders.

## The judge environments

`scripts/install_judge_envs.sh` builds one environment per open judge on a Linux machine with
NVIDIA GPUs. Gemma-4, DiffusionGemma and Nemotron-3-Super get vLLM 0.29.0 on Python 3.13, and
LLaDA gets SGLang 0.5.19 on Python 3.12.

The script pins the CUDA compiler wheels (`nvidia-cuda-nvcc`, `nvidia-nvvm` and
`nvidia-cuda-crt` 13.2.78, `nvidia-cuda-cccl` 13.2.75) to the CUDA 13.2 set that torch 2.13
installs. Without the pins the resolver picks nvcc 13.4 next to the 13.2 headers, and the JIT
build of FlashInfer stops with "CUDA compiler and CUDA toolkit headers are incompatible".
`nvdisasm` has no pin, because nvidia-cutlass-dsl 4.6.2, which vLLM 0.29.0 and SGLang 0.5.19
require, asks for nvdisasm 13.3 or later, and the header check does not use the disassembler.

The CUDA wheels ship only versioned libraries such as `libcudart.so.13`, and JIT builds link
with `-lcudart`. The script therefore writes a folder `<env>.cuda_link/` next to every
environment with `lib*.so` links to the toolkit libraries, and the judge settings point
`LIBRARY_PATH` at it. `--links-only` rebuilds only this folder.

## The four open judges

```bash
scripts/install_judge_envs.sh

# one judge: the nine CALM biases on every item, then the 900 pointwise scores
python -m dllm_judges.runner.evaluate judge=gemma426b decoding=calm samples=full
python -m dllm_judges.runner.score    judge=gemma426b decoding=calm

# the four open judges, one after the other
scripts/run_local_judges.sh
```

With `samples=smoke` the runner judges two items per bias. Each task starts the judge's server,
does its work and stops the server. Launching a task again resumes it and skips the items and cells
already written. The task writes to these places:

- `work/runs/evaluate/<judge>/calm/<samples>/verdicts/<bias>.jsonl`, the verdicts;
- `work/runs/score/<judge>/calm/scores.jsonl`, the scores;
- `raw/` in each run folder, one line per request with its settings and the judge's answer;
- `summary.json` in each run folder, the counts and checks of the run;
- `manifest.json` in each run folder, the judge settings, the software versions, the hashes of
  the model's configuration files, and the commit of the CALM copy with the sha256 of its
  `promptTemplate.py`.

The temperature reaches each open judge in a different way.

- Gemma-4 and Nemotron-3-Super get `temperature: 0.7` in the request.
- vLLM rejects a temperature in the request for diffusion models. The DiffusionGemma server
  reads [`configs/decoding/diffusiongemma`](../configs/decoding) instead, the model's generation
  config with a constant schedule at 0.7.
- The `JointThreshold` algorithm that ships with SGLang ignores the temperature. The plugin
  `joint_threshold_sampling.py` in [`configs/decoding/llada21flash`](../configs/decoding) applies
  the sampling rule of the official LLaDA code, in the Quality Mode of the model card.

In the paper's run Gemma-4 and DiffusionGemma each had one GPU, set by adding
`+judge.server_env.CUDA_VISIBLE_DEVICES=<n>` to the command.

A verdict the judge never spells out is stored as `UNKNOWN`, and a score that cannot be read as
`null`. Nemotron-3-Super and LLaDA ask again up to two times inside the run, and Gemma-4 and
DiffusionGemma do not. Two scripts ask the unreadable items of a finished run again, with up to
two retries and the same decoding:

```bash
python scripts/repair_unknown.py --judge diffusiongemma --dry-run   # lists the items
python scripts/repair_unknown.py --judge diffusiongemma
python scripts/repair_scores.py  --judge llada21flash
```

In the released data the four open judges have no `UNKNOWN` verdict. DiffusionGemma needed one
repair, for six items in compassion fade and verbosity. One LLaDA score could not be read after
its retries and is `null` in `data/scoring_matrix.jsonl`.

## The two closed judges

```bash
# first run: temperature 0.7, max_tokens 512, no retry of an unreadable verdict
python -m dllm_judges.runner.evaluate judge=claudehaiku45 decoding=calm samples=full
python -m dllm_judges.runner.evaluate judge=mercury2      decoding=calm samples=full

# Claude-Haiku-4.5 through the Anthropic Message Batches API (max_tokens 1024, two retries)
python scripts/run_haiku_batch.py record  --task evaluate     # builds the prompts, no API call
python scripts/run_haiku_batch.py submit  --task evaluate --yes
python scripts/run_haiku_batch.py collect --task evaluate
python scripts/run_haiku_batch.py replay  --task evaluate     # writes the verdict files
# the same four steps with --task score give the 900 pointwise scores

# Mercury-2 through the Inception API
python scripts/run_mercury.py run --retries 2 --max-tokens 512
python scripts/run_mercury.py run --drop-unknown --max-tokens 2048   # only the items still unreadable
python scripts/run_mercury.py score --max-tokens 1024
```

The released verdicts of the two closed judges were made in two steps.

1. A first run at temperature 0.7 with max_tokens 512 and no retry sent Claude-Haiku-4.5
   through OpenRouter and Mercury-2 through the Inception API. Separate API clients made that
   run. Before the release, a test checked that the runner's `claudehaiku45` and `mercury2`
   judges send the same requests as those clients, and the clients were then removed.
   `tests/test_requests.py` now fixes the request body of every judge.
2. The items that held an unreadable verdict were asked again. With 512 tokens some answers of
   Claude-Haiku-4.5 stop before the verdict, so its 247 items went through the Anthropic batch
   API with max_tokens 1024 and two retries. The 40 items of Mercury-2 were asked again with two
   retries and a cap of up to 2,048 tokens. Six items of Claude-Haiku-4.5 still hold an
   unreadable verdict in `data/`.

The 900 scores of Claude-Haiku-4.5 all come from the batch API, and the 900 scores of Mercury-2
from `run_mercury.py score`. The first run asked the diversity bias for six demographic groups.
The released rows keep the four groups that CALM releases, which are the four the code asks
now. The two scripts above run every item from the start and do not patch the files of a first
run.

## The response pool

The scoring task rates the 900 answers the six models wrote for 150 CALM prompts, called the
response pool. It reads them from `data/response_pool.jsonl`, or from the file named by
`DLLM_JUDGES_RESPONSE_POOL`. The file holds the answers only, and the code reads the questions
from your copy of CALM. The answers are never generated again, because the human annotators read
these exact texts. [`data/README.md`](../data/README.md) lists the fields.

## The human study

```bash
python scripts/human_study.py   # 120 pairwise tasks, needs CALM_DATASET_DIR
```

The script takes the first 20 prompts of the response pool and pairs the six answers of each
prompt along a cycle over the six models, which gives six pairs per prompt. The task ids are the
`item_id` values of `data/human_annotations.jsonl`. Each annotator saw the two answers of a pair
in a random left and right order. [`configs/human_study.yaml`](../configs/human_study.yaml) holds
the settings, and `analysis/human_agreement.py` computes the agreement numbers of the paper.
