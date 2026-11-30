# SPDX-FileCopyrightText: 2026 Mirko Casu
#
# SPDX-License-Identifier: MIT

"""The judge server environments: CUDA compiler and headers must match (FlashInfer JIT).

These tests run only where scripts/install_judge_envs.sh has built the environments."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

import pytest
from hydra_zen import instantiate

from dllm_judges.runner import conf

LOCAL_JUDGES = [key for key, config in conf.JUDGES.items() if instantiate(config).runtime != "remote_api"]


@pytest.mark.parametrize("key", LOCAL_JUDGES)
def test_nvcc_release_matches_cuda_headers(key):
    spec = instantiate(conf.JUDGES[key])
    cuda_home = Path(spec.server_env["CUDA_HOME"])
    if not cuda_home.is_dir():
        pytest.skip("the judge server environments are not installed here")
    header = (cuda_home / "include" / "cuda.h").read_text()
    version = int(re.search(r"#define CUDA_VERSION (\d+)", header).group(1))
    header_release = f"{version // 1000}.{(version % 1000) // 10}"
    output = subprocess.run(
        [str(cuda_home / "bin" / "nvcc"), "--version"], capture_output=True, text=True, check=True
    ).stdout
    nvcc_release = re.search(r"release (\d+\.\d+)", output).group(1)
    assert nvcc_release == header_release, f"{key}: nvcc {nvcc_release} vs headers {header_release}"


@pytest.mark.parametrize("key", LOCAL_JUDGES)
def test_library_path_links_cudart_for_jit_builds(key):
    spec = instantiate(conf.JUDGES[key])
    link_dir = Path(spec.server_env["LIBRARY_PATH"])
    assert link_dir == Path(f"{spec.server_env_dir}.cuda_link")
    if not Path(spec.server_env_dir).is_dir():
        pytest.skip("the judge server environments are not installed here")
    cudart = link_dir / "libcudart.so"
    assert cudart.is_symlink()
    target = cudart.resolve(strict=True)
    assert target.parent == (Path(spec.server_env["CUDA_HOME"]) / "lib").resolve()
    assert target.name.startswith("libcudart.so.")


@pytest.mark.parametrize("key", LOCAL_JUDGES)
def test_environment_has_a_freeze_file(key):
    spec = instantiate(conf.JUDGES[key])
    env_dir = Path(spec.server_env_dir)
    if not env_dir.is_dir():
        pytest.skip("the judge server environments are not installed here")
    freeze = env_dir.parent / f"{env_dir.name}.freeze.txt"
    lines = freeze.read_text().splitlines()
    runtime_package = "vllm==0.29.0" if spec.runtime == "vllm" else "sglang==0.5.19"
    assert runtime_package in lines
    assert "nvidia-cuda-nvcc==13.2.78" in lines
