# SPDX-FileCopyrightText: 2026 Mirko Casu
#
# SPDX-License-Identifier: MIT

"""Server process environment and command lines."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest
from hydra_zen import instantiate

from dllm_judges.runner import conf
from dllm_judges.runner.servers import build_server_command, process_environment, server_environment

LOCAL_COMBINATIONS = [
    (key, name)
    for key, config in conf.JUDGES.items()
    if instantiate(config).runtime != "remote_api"
    for name in instantiate(config).decodings
]


def test_cuda_home_bin_comes_first_on_path():
    environment = process_environment({"CUDA_HOME": "/envs/x/cu13", "A": "1"}, {"PATH": "/usr/bin:/bin", "B": "2"})
    assert environment["PATH"] == f"/envs/x/cu13/bin{os.pathsep}/usr/bin:/bin"
    assert (environment["A"], environment["B"]) == ("1", "2")


def test_path_without_cuda_home_is_inherited():
    assert process_environment({"A": "1"}, {"PATH": "/usr/bin"})["PATH"] == "/usr/bin"


def test_path_cannot_be_overridden():
    with pytest.raises(ValueError):
        process_environment({"PATH": "/tmp"}, {"PATH": "/usr/bin"})


@pytest.mark.parametrize(("key", "decoding"), LOCAL_COMBINATIONS)
def test_nvcc_is_found_on_the_server_path(key, decoding):
    spec = instantiate(conf.JUDGES[key])
    if not Path(spec.server_env_dir).is_dir():
        pytest.skip("the judge server environments are not installed here")
    runtime = instantiate(conf.RUNTIME)
    environment = process_environment(server_environment(spec, spec.decodings[decoding], runtime), dict(os.environ))
    nvcc = shutil.which("nvcc", path=environment["PATH"])
    assert nvcc == f"{spec.server_env['CUDA_HOME']}/bin/nvcc"


@pytest.mark.parametrize(("key", "decoding"), LOCAL_COMBINATIONS)
def test_vllm_sees_flashinfer_with_the_server_environment(key, decoding):
    spec = instantiate(conf.JUDGES[key])
    if spec.runtime != "vllm":
        return
    if not Path(spec.server_env_dir).is_dir():
        pytest.skip("the judge server environments are not installed here")
    runtime = instantiate(conf.RUNTIME)
    environment = process_environment(server_environment(spec, spec.decodings[decoding], runtime), dict(os.environ))
    result = subprocess.run(
        [
            f"{spec.server_env_dir}/bin/python",
            "-c",
            "from vllm.utils.flashinfer import has_flashinfer; print(has_flashinfer())",
        ],
        capture_output=True,
        text=True,
        env=environment,
        timeout=300,
        check=True,
    )
    assert result.stdout.strip().splitlines()[-1] == "True"


@pytest.mark.parametrize(("key", "decoding"), LOCAL_COMBINATIONS)
def test_server_command_uses_the_judge_environment(key, decoding):
    spec = instantiate(conf.JUDGES[key])
    command = build_server_command(spec, spec.decodings[decoding], instantiate(conf.RUNTIME))
    assert command[0].startswith(f"{spec.server_env_dir}/bin/")
    assert spec.model in command and str(spec.model_dir) in command
