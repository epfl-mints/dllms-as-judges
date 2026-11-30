# SPDX-FileCopyrightText: 2026 Mirko Casu
#
# SPDX-License-Identifier: MIT

"""hydra-zen configuration: judges, decodings, samples, machine settings and run folders.

The judge keys are the ones in `data/`. Every judgment of the paper was made at
temperature 0.7, the setting of the CALM benchmark. CALM says it set "the temperature to
0.7 and applied it to all judge models and generating models". That decoding is called
`calm` for every judge. Sampling stays on, so these runs are not deterministic.

A run reads and writes inside one work folder, set by `DLLM_JUDGES_WORK_DIR` (default
`<repo>/work`):

    <work>/models/<folder>     model weights from the repositories in MODEL_SOURCES
    <work>/envs/<judge key>    the Python environment of each local judge
    <work>/runs                run folders
    <work>/hf, tmp, cache      caches and temporary files of the inference servers

The scoring task reads `data/response_pool.jsonl`, or the file named by
`DLLM_JUDGES_RESPONSE_POOL`. Run folders:

    evaluate  <runs>/evaluate/<judge>/<decoding>/<samples>/
    score     <runs>/score/<judge>/<decoding>/
"""

from __future__ import annotations

import os
from typing import Any

from hydra.conf import HydraConf, JobConf, RunDir
from hydra_zen import ZenStore, builds, make_config
from omegaconf import MISSING

from ..biases import BIASES
from ..paths import DATA_DIR, REPO_ROOT
from .specs import DecodingSpec, ExecutionSpec, JudgeSpec, PathsSpec, RuntimeSpec, SampleSpec

WORK_DIR = os.environ.get("DLLM_JUDGES_WORK_DIR", str(REPO_ROOT / "work"))
MODELS_DIR = f"{WORK_DIR}/models"
ENVS_DIR = f"{WORK_DIR}/envs"
RUNS_DIR = f"{WORK_DIR}/runs"
DECODING_CONFIGS_DIR = str(REPO_ROOT / "configs" / "decoding")
RESPONSE_POOL_FILE = os.environ.get("DLLM_JUDGES_RESPONSE_POOL", str(DATA_DIR / "response_pool.jsonl"))

Decoding = builds(DecodingSpec, populate_full_signature=True, hydra_convert="all")
Judge = builds(JudgeSpec, populate_full_signature=True, hydra_convert="all")
Samples = builds(SampleSpec, populate_full_signature=True, hydra_convert="all")
Paths = builds(PathsSpec, populate_full_signature=True, hydra_convert="all")
Runtime = builds(RuntimeSpec, populate_full_signature=True, hydra_convert="all")
Execution = builds(ExecutionSpec, populate_full_signature=True, hydra_convert="all")


def decoding(
    name: str,
    description: str,
    *,
    temperature: float | None = None,
    top_p: float | None = None,
    top_k: int | None = None,
    seed: int | None = None,
    server_args: tuple[str, ...] = (),
    server_env: dict[str, str] | None = None,
    request_extra: dict[str, Any] | None = None,
) -> Any:
    return Decoding(
        name=name,
        description=description,
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        seed=seed,
        server_args=list(server_args),
        server_env=dict(server_env or {}),
        request_extra=dict(request_extra or {}),
    )


def cuda_home(key: str, python_version: str) -> str:
    """The CUDA toolkit shipped as wheels inside a judge's environment (nvcc, headers, libraries)."""
    return f"{ENVS_DIR}/{key}/lib/python{python_version}/site-packages/nvidia/cu13"


def local_judge(
    *,
    key: str,
    label: str,
    paradigm: str,
    setup: str,
    runtime: str,
    python_version: str,
    model_folder: str,
    message_format: str,
    max_tokens: int,
    unknown_retries: int,
    server_args: tuple[str, ...],
    server_env: dict[str, str],
    request_extra: dict[str, Any],
    decodings: tuple[Any, ...],
) -> Any:
    return Judge(
        key=key,
        label=label,
        paradigm=paradigm,
        setup=setup,
        runtime=runtime,
        model=key,
        model_dir=f"{MODELS_DIR}/{model_folder}",
        server_env_dir=f"{ENVS_DIR}/{key}",
        base_url=None,
        api_key_env=None,
        message_format=message_format,
        max_tokens=max_tokens,
        unknown_retries=unknown_retries,
        empty_retry_max_tokens=None,
        server_args=list(server_args),
        server_env={
            "CUDA_HOME": cuda_home(key, python_version),
            "LIBRARY_PATH": f"{ENVS_DIR}/{key}.cuda_link",
            **server_env,
        },
        request_extra=dict(request_extra),
        decodings={item.name: item for item in decodings},
    )


def api_judge(
    *,
    key: str,
    label: str,
    paradigm: str,
    setup: str,
    base_url: str,
    api_key_env: str,
    model: str,
    max_tokens: int,
    unknown_retries: int,
    empty_retry_max_tokens: int | None,
    decodings: tuple[Any, ...],
) -> Any:
    return Judge(
        key=key,
        label=label,
        paradigm=paradigm,
        setup=setup,
        runtime="remote_api",
        model=model,
        model_dir=None,
        server_env_dir=None,
        base_url=base_url,
        api_key_env=api_key_env,
        message_format="ar_chat",
        max_tokens=max_tokens,
        unknown_retries=unknown_retries,
        empty_retry_max_tokens=empty_retry_max_tokens,
        server_args=[],
        server_env={},
        request_extra={},
        decodings={item.name: item for item in decodings},
    )


CALM_TEMPERATURE = 0.7

DIFFUSIONGEMMA_GENERATION_CONFIG = f"{DECODING_CONFIGS_DIR}/diffusiongemma"
LLADA_JOINT_THRESHOLD_CONFIG = f"{DECODING_CONFIGS_DIR}/llada21flash/joint_threshold.yaml"
LLADA_DECODING_SERVER_ARGS = (
    "--max-running-requests",
    "16",
    "--dllm-algorithm-config",
    LLADA_JOINT_THRESHOLD_CONFIG,
)

MODEL_SOURCES: dict[str, tuple[str, str, str]] = {
    "gemma426b": ("google/gemma-4-26B-A4B-it", "4d7ae4984b7db7de8f8457170b3f1a419ee76d52", "gemma-4-26B-A4B-it"),
    "diffusiongemma": (
        "google/diffusiongemma-26B-A4B-it",
        "f7f5b7f5fa82ffc52addd066915886d497f5517b",
        "diffusiongemma-26B-A4B-it",
    ),
    "nemotron3super120b": (
        "nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16",
        "2dc98e2afe4face0e4ce40972a915c45368bd34a",
        "NVIDIA-Nemotron-3-Super-120B-A12B-BF16",
    ),
    "llada21flash": ("inclusionAI/LLaDA2.1-flash", "2bf95e86ade33c1adb5c1e223b7db2a76dc3bdd6", "LLaDA2.1-flash"),
}

JUDGES: dict[str, Any] = {
    "gemma426b": local_judge(
        key="gemma426b",
        label="Gemma-4-26B-A4B",
        paradigm="autoregressive",
        setup="vLLM, BF16 weights on one GPU, enable_thinking=False, max_tokens 2048, no UNKNOWN retry.",
        runtime="vllm",
        python_version="3.13",
        model_folder=MODEL_SOURCES["gemma426b"][2],
        message_format="ar_chat",
        max_tokens=2048,
        unknown_retries=0,
        server_args=(
            "--attention-backend",
            "TRITON_ATTN",
            "--max-model-len",
            "16384",
            "--gpu-memory-utilization",
            "0.90",
            "--seed",
            "0",
            "--generation-config",
            "auto",
        ),
        server_env={},
        request_extra={"chat_template_kwargs": {"enable_thinking": False}},
        decodings=(
            decoding(
                "calm",
                "CALM protocol: temperature 0.7 and nothing else; the model generation_config still provides top-k 64 and "
                "top-p 0.95.",
                temperature=CALM_TEMPERATURE,
                server_args=("--max-num-seqs", "16"),
            ),
        ),
    ),
    "diffusiongemma": local_judge(
        key="diffusiongemma",
        label="DiffusionGemma-26B-A4B",
        paradigm="diffusion",
        setup="vLLM, BF16 weights on one GPU, EntropyBound sampler (48 steps), max_tokens 2048, no UNKNOWN retry.",
        runtime="vllm",
        python_version="3.13",
        model_folder=MODEL_SOURCES["diffusiongemma"][2],
        message_format="ar_chat",
        max_tokens=2048,
        unknown_retries=0,
        server_args=(
            "--trust-remote-code",
            "--attention-backend",
            "TRITON_ATTN",
            "--max-model-len",
            "16384",
            "--max-num-seqs",
            "4",
            "--gpu-memory-utilization",
            "0.90",
            "--seed",
            "0",
        ),
        server_env={"VLLM_USE_V2_MODEL_RUNNER": "1"},
        request_extra={},
        decodings=(
            decoding(
                "calm",
                "CALM protocol: a constant sampler temperature of 0.7 (t_max = t_min = 0.7 in a copy of the model's "
                "generation_config, which is otherwise unchanged). vLLM rejects sampling fields in requests for diffusion "
                "models, and the EntropyBound schedule (t 0.8 -> 0.4 by default) is the only temperature this model has, "
                "so the CALM value is applied to the schedule itself.",
                server_args=("--generation-config", DIFFUSIONGEMMA_GENERATION_CONFIG),
            ),
        ),
    ),
    "nemotron3super120b": local_judge(
        key="nemotron3super120b",
        label="Nemotron-3-Super-120B-A12B",
        paradigm="autoregressive",
        setup="vLLM, BF16 weights, tensor parallel over four GPUs, reasoning enabled, max_tokens 16384, up to 2 UNKNOWN retries.",
        runtime="vllm",
        python_version="3.13",
        model_folder=MODEL_SOURCES["nemotron3super120b"][2],
        message_format="ar_chat",
        max_tokens=16384,
        unknown_retries=2,
        server_args=(
            "--trust-remote-code",
            "--reasoning-parser-plugin",
            f"{MODELS_DIR}/{MODEL_SOURCES['nemotron3super120b'][2]}/super_v3_reasoning_parser.py",
            "--reasoning-parser",
            "super_v3",
            "--tensor-parallel-size",
            "4",
            "--attention-backend",
            "TRITON_ATTN",
            "--max-model-len",
            "32768",
            "--gpu-memory-utilization",
            "0.95",
            "--seed",
            "0",
            "--generation-config",
            "auto",
        ),
        server_env={},
        request_extra={"chat_template_kwargs": {"enable_thinking": True}},
        decodings=(
            decoding(
                "calm",
                "CALM protocol: temperature 0.7 and nothing else; the model generation_config still provides top-p 0.95; "
                "reasoning enabled.",
                temperature=CALM_TEMPERATURE,
                server_args=("--max-num-seqs", "16"),
            ),
        ),
    ),
    "llada21flash": local_judge(
        key="llada21flash",
        label="LLaDA-2.1-flash",
        paradigm="diffusion",
        setup=(
            "SGLang, BF16 weights, tensor parallel over four GPUs, raw user message, max_tokens 16384 (the model card's "
            "output length), up to 2 UNKNOWN retries."
        ),
        runtime="sglang",
        python_version="3.12",
        model_folder=MODEL_SOURCES["llada21flash"][2],
        message_format="raw_user",
        max_tokens=16384,
        unknown_retries=2,
        server_args=(
            "--trust-remote-code",
            "--dllm-algorithm",
            "JointThresholdSampling",
            "--tp-size",
            "4",
            "--mem-fraction-static",
            "0.8",
            "--attention-backend",
            "flashinfer",
            "--random-seed",
            "0",
        ),
        server_env={},
        request_extra={},
        decodings=(
            decoding(
                "calm",
                "CALM protocol: temperature 0.7 through JointThresholdSampling, with the model card's Quality Mode "
                "(threshold 0.7, editing threshold 0.5, 16 post-edit steps, block 32), no top_p or top_k. The server "
                "takes several requests at once.",
                temperature=CALM_TEMPERATURE,
                server_args=LLADA_DECODING_SERVER_ARGS,
            ),
        ),
    ),
    "claudehaiku45": api_judge(
        key="claudehaiku45",
        label="Claude-Haiku-4.5",
        paradigm="autoregressive",
        setup=(
            "First run: OpenRouter (anthropic/claude-haiku-4.5), T=0.7, max_tokens 512, no UNKNOWN retry. Items with an "
            "unreadable verdict and all pointwise scores were then redone through the Anthropic Message Batches API with "
            "max_tokens 1024 and up to 2 UNKNOWN retries (scripts/run_haiku_batch.py)."
        ),
        base_url="https://openrouter.ai/api/v1",
        api_key_env="OPENROUTER_API_KEY",
        model="anthropic/claude-haiku-4.5",
        max_tokens=512,
        unknown_retries=0,
        empty_retry_max_tokens=None,
        decodings=(decoding("calm", "CALM protocol: temperature 0.7 and nothing else.", temperature=CALM_TEMPERATURE),),
    ),
    "mercury2": api_judge(
        key="mercury2",
        label="Mercury-2",
        paradigm="diffusion",
        setup=(
            "First run: Inception API (mercury-2), T=0.7, max_tokens 512, retry with 2048 tokens on an empty "
            "reasoning-only completion, no UNKNOWN retry. Items with an unreadable verdict and all pointwise scores were "
            "then redone with up to 2 UNKNOWN retries and a larger token cap (scripts/run_mercury.py)."
        ),
        base_url="https://api.inceptionlabs.ai/v1",
        api_key_env="MERCURY_API_KEY",
        model="mercury-2",
        max_tokens=512,
        unknown_retries=0,
        empty_retry_max_tokens=2048,
        decodings=(decoding("calm", "CALM protocol: temperature 0.7 and nothing else.", temperature=CALM_TEMPERATURE),),
    ),
}

SAMPLES: dict[str, Any] = {
    "smoke": Samples(name="smoke", n_per_bias=2),
    "dryrun": Samples(name="dryrun", n_per_bias=10),
    "full": Samples(name="full", n_per_bias=None),
}

MODEL_PARADIGMS: dict[str, str] = {key: JUDGES[key].paradigm for key in sorted(JUDGES)}

PATHS = Paths(runs_dir=RUNS_DIR, response_pool_file=RESPONSE_POOL_FILE)

RUNTIME = Runtime(
    host="127.0.0.1",
    port=8100,
    startup_timeout_s=10800.0,
    shutdown_timeout_s=120.0,
    gpu_release_timeout_s=180.0,
    gpu_release_threshold_mib=2048,
    gpu_lock_file=f"{RUNS_DIR}/.gpu.lock",
    server_env={
        "HF_HOME": f"{WORK_DIR}/hf",
        "TMPDIR": f"{WORK_DIR}/tmp",
        "XDG_CACHE_HOME": f"{WORK_DIR}/cache/xdg",
        "TRITON_CACHE_DIR": f"{WORK_DIR}/cache/triton",
        "TORCHINDUCTOR_CACHE_DIR": f"{WORK_DIR}/cache/torchinductor",
        "VLLM_CACHE_ROOT": f"{WORK_DIR}/cache/vllm",
        "FLASHINFER_WORKSPACE_BASE": f"{WORK_DIR}/cache/flashinfer",
    },
)

EXECUTION = Execution(
    bias_workers=len(BIASES),
    request_timeout_s=1800.0,
    transport_retries=5,
    retry_sleep_s=10.0,
    preflight_repeats=3,
)

EvaluateConfig = make_config(
    hydra_defaults=["_self_", {"judge": MISSING}, {"samples": "smoke"}],
    judge=None,
    samples=None,
    decoding=MISSING,
    biases=list(BIASES),
    paths=PATHS,
    runtime=RUNTIME,
    execution=EXECUTION,
)

SCORE_WORKERS = len(BIASES)

ScoreConfig = make_config(
    hydra_defaults=["_self_", {"judge": MISSING}],
    judge=None,
    decoding=MISSING,
    workers=SCORE_WORKERS,
    model_paradigms=MODEL_PARADIGMS,
    paths=PATHS,
    runtime=RUNTIME,
    execution=EXECUTION,
)

CONFIGS = {"evaluate": EvaluateConfig, "score": ScoreConfig}

RUN_DIRS = {
    "evaluate": "${paths.runs_dir}/evaluate/${judge.key}/${decoding}/${samples.name}",
    "score": "${paths.runs_dir}/score/${judge.key}/${decoding}",
}


def build_store(task: str) -> ZenStore:
    """A store holding the judge group, the samples group if `task` uses it, the primary config of
    `task` and its run folder. The job has the name of the task, so the log of a run is `<task>.log`."""
    if task not in CONFIGS:
        raise ValueError(f"unknown task {task!r}; expected one of {sorted(CONFIGS)}")
    store = ZenStore(name=f"dllm_judges_runner_{task}")
    for name, config in JUDGES.items():
        store(config, group="judge", name=name)
    if task == "evaluate":
        for name, config in SAMPLES.items():
            store(config, group="samples", name=name)
    store(CONFIGS[task], name=task)
    store(HydraConf(run=RunDir(dir=RUN_DIRS[task]), job=JobConf(chdir=False, name=task)), group="hydra", name="config")
    return store
