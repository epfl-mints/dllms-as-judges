# SPDX-FileCopyrightText: 2026 Mirko Casu
#
# SPDX-License-Identifier: MIT

"""Every judge and decoding composes through Hydra into valid specs, with the settings of the paper."""

from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path

import pytest
import yaml
from hydra import compose, initialize
from hydra_zen import instantiate

from dllm_judges.biases import BIASES
from dllm_judges.runner import conf
from dllm_judges.runner.cli import main, task_in
from dllm_judges.runner.specs import JudgeSpec, SampleSpec

REPO_ROOT = Path(__file__).resolve().parents[1]
PANEL_KEYS = {"mercury2", "llada21flash", "diffusiongemma", "claudehaiku45", "nemotron3super120b", "gemma426b"}
LOCAL_JUDGE_KEYS = ["gemma426b", "diffusiongemma", "nemotron3super120b", "llada21flash"]
COMBINATIONS = [(key, name) for key, config in conf.JUDGES.items() for name in instantiate(config).decodings]


def test_panel_is_the_paper_panel():
    judges = {key: instantiate(config) for key, config in conf.JUDGES.items()}
    assert set(judges) == PANEL_KEYS
    assert {spec.paradigm for spec in judges.values()} == {"diffusion", "autoregressive"}
    assert sum(spec.paradigm == "diffusion" for spec in judges.values()) == 3
    for key, spec in judges.items():
        assert isinstance(spec, JudgeSpec)
        assert spec.key == key


def test_judge_keys_are_the_keys_of_the_released_data():
    assert {path.name for path in (REPO_ROOT / "data" / "calm_verdicts").iterdir() if path.is_dir()} == PANEL_KEYS


@pytest.mark.parametrize("key", sorted(conf.JUDGES))
def test_every_judge_has_the_calm_decoding(key):
    """CALM sets only the temperature, so every other sampling field stays at the model default. vLLM
    takes no sampling field for diffusion models, so DiffusionGemma reads it from its generation config."""
    spec = instantiate(conf.JUDGES[key])
    calm = spec.decodings["calm"]
    if key == "diffusiongemma":
        assert calm.temperature is None
        index = calm.server_args.index("--generation-config")
        assert calm.server_args[index + 1] == conf.DIFFUSIONGEMMA_GENERATION_CONFIG
    else:
        assert calm.temperature == conf.CALM_TEMPERATURE == 0.7
    assert (calm.top_p, calm.top_k, calm.seed) == (None, None, None)
    assert not calm.request_extra


@pytest.mark.parametrize("key", LOCAL_JUDGE_KEYS)
def test_local_judges_use_their_own_environment_and_the_official_weights(key):
    spec = instantiate(conf.JUDGES[key])
    assert spec.runtime in ("vllm", "sglang")
    assert spec.server_env_dir == f"{conf.ENVS_DIR}/{key}"
    repository, revision, folder = conf.MODEL_SOURCES[key]
    assert spec.model_dir == f"{conf.MODELS_DIR}/{folder}"
    assert repository.split("/")[0] in ("google", "nvidia", "inclusionAI") and repository.endswith(folder)
    assert len(revision) == 40
    assert "nvfp4" not in spec.model_dir.lower()
    for decoding in spec.decodings.values():
        args = [*spec.server_args, *decoding.server_args]
        assert "--moe-backend" not in args and "--moe-runner-backend" not in args and "--linear-backend" not in args


def test_the_local_judges_are_the_four_with_model_sources():
    local = {key for key, config in conf.JUDGES.items() if instantiate(config).runtime != "remote_api"}
    assert local == set(LOCAL_JUDGE_KEYS) == set(conf.MODEL_SOURCES)


@pytest.mark.parametrize(("key", "decoding"), COMBINATIONS)
def test_server_environment_has_no_conflicts_and_keeps_caches_in_the_work_folder(key, decoding):
    from dllm_judges.runner.servers import server_environment

    spec = instantiate(conf.JUDGES[key])
    runtime = instantiate(conf.RUNTIME)
    if spec.runtime == "remote_api":
        return
    env = server_environment(spec, spec.decodings[decoding], runtime)
    for name in (
        "HF_HOME",
        "TMPDIR",
        "XDG_CACHE_HOME",
        "TRITON_CACHE_DIR",
        "TORCHINDUCTOR_CACHE_DIR",
        "VLLM_CACHE_ROOT",
        "FLASHINFER_WORKSPACE_BASE",
    ):
        assert env[name].startswith(f"{conf.WORK_DIR}/"), name


@pytest.mark.parametrize("key", LOCAL_JUDGE_KEYS)
def test_cuda_home_is_the_toolkit_of_the_judge_environment(key):
    spec = instantiate(conf.JUDGES[key])
    cuda = Path(spec.server_env["CUDA_HOME"])
    assert str(cuda).startswith(f"{spec.server_env_dir}/lib/python3.")
    assert cuda.parts[-2:] == ("nvidia", "cu13")
    if Path(spec.server_env_dir).is_dir():
        assert (cuda / "bin" / "nvcc").is_file() and (cuda / "include").is_dir() and (cuda / "lib").is_dir()


@pytest.mark.parametrize(("key", "decoding"), COMBINATIONS)
def test_no_server_flag_is_given_twice(key, decoding):
    spec = instantiate(conf.JUDGES[key])
    flags = [arg for arg in [*spec.server_args, *spec.decodings[decoding].server_args] if arg.startswith("--")]
    assert len(flags) == len(set(flags)), flags


def test_diffusiongemma_generation_config_sets_a_constant_temperature():
    path = Path(conf.DIFFUSIONGEMMA_GENERATION_CONFIG) / "generation_config.json"
    calm = json.loads(path.read_text())
    assert (calm["t_max"], calm["t_min"]) == (0.7, 0.7)
    assert calm["sampler_config"]["_cls_name"] == "EntropyBoundSamplerConfig" and calm["max_denoising_steps"] == 48
    model_file = Path(conf.MODELS_DIR) / conf.MODEL_SOURCES["diffusiongemma"][2] / "generation_config.json"
    if model_file.is_file():
        original = json.loads(model_file.read_text())
        assert {k: v for k, v in calm.items() if k not in ("t_max", "t_min")} == {
            k: v for k, v in original.items() if k not in ("t_max", "t_min")
        }


def test_diffusiongemma_requests_carry_no_sampling_field():
    """vLLM 0.29 answers HTTP 400 to these fields for a diffusion model."""
    rejected = {"temperature", "min_p", "seed", "min_tokens", "logit_bias", "bad_words", "allowed_token_ids"}
    spec = instantiate(conf.JUDGES["diffusiongemma"])
    for decoding in spec.decodings.values():
        assert decoding.temperature is None and decoding.seed is None
        assert not rejected & set(decoding.request_extra)
    assert not rejected & set(spec.request_extra)


@pytest.mark.parametrize("key", LOCAL_JUDGE_KEYS)
def test_vllm_judges_pin_the_attention_kernel_for_every_decoding(key):
    spec = instantiate(conf.JUDGES[key])
    if spec.runtime != "vllm":
        return
    args = spec.server_args
    assert args[args.index("--attention-backend") + 1] == "TRITON_ATTN"
    for decoding in spec.decodings.values():
        assert "--attention-backend" not in decoding.server_args, decoding.name


def test_llada_follows_the_model_card_and_samples_with_the_official_rule():
    spec = instantiate(conf.JUDGES["llada21flash"])
    args = spec.server_args
    assert args[args.index("--dllm-algorithm") + 1] == "JointThresholdSampling"
    assert args[args.index("--mem-fraction-static") + 1] == "0.8"
    assert args[args.index("--attention-backend") + 1] == "flashinfer"
    assert spec.max_tokens == 16384
    assert spec.message_format == "raw_user"
    assert spec.decodings["calm"].temperature == 0.7
    plugin = REPO_ROOT / "configs" / "decoding" / "llada21flash" / "joint_threshold_sampling.py"
    assert "Algorithm = JointThresholdSampling" in plugin.read_text()
    installed = (
        Path(spec.server_env_dir)
        / "lib"
        / "python3.12"
        / "site-packages"
        / "sglang"
        / "srt"
        / "dllm"
        / "algorithm"
        / plugin.name
    )
    if installed.is_file():
        assert installed.read_bytes() == plugin.read_bytes()


def test_llada_joint_threshold_config_is_quality_mode():
    assert yaml.safe_load(Path(conf.LLADA_JOINT_THRESHOLD_CONFIG).read_text()) == {
        "threshold": 0.7,
        "edit_threshold": 0.5,
        "max_post_edit_steps": 16,
        "block_size": 32,
    }
    spec = instantiate(conf.JUDGES["llada21flash"])
    assert "--dllm-algorithm-config" not in spec.server_args and "--max-running-requests" not in spec.server_args
    for name, decoding in spec.decodings.items():
        args = decoding.server_args
        assert args[args.index("--dllm-algorithm-config") + 1] == conf.LLADA_JOINT_THRESHOLD_CONFIG, name
        assert "--max-running-requests" in args, name


def test_decoding_files_sit_inside_the_repository():
    for path in (conf.DIFFUSIONGEMMA_GENERATION_CONFIG, conf.LLADA_JOINT_THRESHOLD_CONFIG):
        assert Path(path).exists() and REPO_ROOT in Path(path).resolve().parents


@pytest.mark.parametrize(("key", "decoding"), COMBINATIONS)
def test_evaluate_config_composes(key, decoding, tmp_path):
    conf.build_store("evaluate").add_to_hydra_store(overwrite_ok=True)
    with initialize(version_base="1.3", config_path=None):
        cfg = compose(config_name="evaluate", overrides=[f"judge={key}", f"decoding={decoding}", "samples=smoke"])
    task_in(tmp_path, "evaluate").validate(cfg)
    judge = instantiate(cfg.judge)
    samples = instantiate(cfg.samples)
    assert isinstance(judge, JudgeSpec) and judge.key == key
    assert decoding in judge.decodings
    assert isinstance(samples, SampleSpec) and samples.n_per_bias == 2
    assert list(cfg.biases) == list(BIASES)


@pytest.mark.parametrize(
    ("task", "overrides", "folder"),
    [
        ("evaluate", ["judge=gemma426b", "decoding=calm", "samples=dryrun"], "evaluate/gemma426b/calm/dryrun"),
        ("score", ["judge=mercury2", "decoding=calm"], "score/mercury2/calm"),
    ],
)
def test_the_run_folder_follows_the_judge_the_decoding_and_the_task_settings(task, overrides, folder):
    conf.build_store(task).add_to_hydra_store(overwrite_ok=True)
    with initialize(version_base="1.3", config_path=None):
        cfg = compose(config_name=task, overrides=overrides, return_hydra_config=True)
    assert cfg.hydra.run.dir == f"{conf.RUNS_DIR}/{folder}"
    assert cfg.hydra.job.name == task


@pytest.mark.parametrize("task", ["evaluate", "score"])
def test_help_prints_the_task_and_every_judge_with_its_decodings(task, monkeypatch, capsys):
    module = importlib.import_module(f"dllm_judges.runner.{task}")
    monkeypatch.setattr(sys, "argv", [task, "--help"])
    main(task, module.__doc__)
    printed = capsys.readouterr().out
    assert f"python -m dllm_judges.runner.{task} judge=<key> decoding=<name>" in printed
    for key, decoding in COMBINATIONS:
        line = next(line for line in printed.splitlines() if line.split()[:1] == [key])
        assert decoding in line.replace(",", " ").split()


def test_the_work_folder_follows_the_environment_variable(monkeypatch, tmp_path):
    monkeypatch.setenv("DLLM_JUDGES_WORK_DIR", str(tmp_path))
    try:
        reloaded = importlib.reload(conf)
        assert f"{tmp_path}/models" == reloaded.MODELS_DIR and f"{tmp_path}/runs" == reloaded.RUNS_DIR
        assert instantiate(reloaded.JUDGES["gemma426b"]).server_env_dir == f"{tmp_path}/envs/gemma426b"
    finally:
        monkeypatch.undo()
        importlib.reload(conf)


def test_the_guide_names_the_models_revisions_and_server_versions_of_the_config():
    readme = (REPO_ROOT / "docs" / "running_the_judges.md").read_text()
    for repository, revision, folder in conf.MODEL_SOURCES.values():
        assert repository in readme and revision in readme and f"work/models/{folder}" in readme
    install = (REPO_ROOT / "scripts" / "install_judge_envs.sh").read_text()
    for package, label in (("vllm==0.29.0", "vLLM 0.29.0"), ("sglang[all]==0.5.19", "SGLang 0.5.19")):
        assert package in install and label in readme
    for key in PANEL_KEYS:
        assert f"`{key}`" in readme


def test_the_response_pool_path_follows_the_environment_variable(monkeypatch, tmp_path):
    monkeypatch.setenv("DLLM_JUDGES_RESPONSE_POOL", str(tmp_path / "pool.jsonl"))
    try:
        reloaded = importlib.reload(conf)
        assert instantiate(reloaded.PATHS).response_pool_file == str(tmp_path / "pool.jsonl")
    finally:
        monkeypatch.undo()
        importlib.reload(conf)
    assert instantiate(conf.PATHS).response_pool_file.endswith("response_pool.jsonl")
