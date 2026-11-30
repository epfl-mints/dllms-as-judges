# SPDX-FileCopyrightText: 2026 Mirko Casu
#
# SPDX-License-Identifier: MIT

"""Start, health-check and stop the local inference server of one run."""

from __future__ import annotations

import contextlib
import fcntl
import json
import logging
import os
import shutil
import signal
import socket
import subprocess
import time
from collections.abc import Iterator
from pathlib import Path

import requests

from .specs import LOCAL_RUNTIMES, DecodingSpec, JudgeSpec, RuntimeSpec

log = logging.getLogger(__name__)


class ServerStartupError(RuntimeError):
    """The local server did not come up, or it exited while starting."""


def server_executable(spec: JudgeSpec) -> Path:
    """The program that starts the server, inside the judge's own environment."""
    return Path(str(spec.server_env_dir)) / "bin" / LOCAL_RUNTIMES[spec.runtime].program


def build_server_command(spec: JudgeSpec, decoding: DecodingSpec, runtime: RuntimeSpec) -> list[str]:
    return [
        str(server_executable(spec)),
        *LOCAL_RUNTIMES[spec.runtime].launch,
        str(spec.model_dir),
        "--served-model-name",
        spec.model,
        "--host",
        runtime.host,
        "--port",
        str(runtime.port),
        *spec.server_args,
        *decoding.server_args,
    ]


def server_environment(spec: JudgeSpec, decoding: DecodingSpec, runtime: RuntimeSpec) -> dict[str, str]:
    """Machine, judge and decoding variables for the server. A key may be set at one level only."""
    layers = {
        "runtime": runtime.server_env,
        f"judge {spec.key}": spec.server_env,
        f"decoding {decoding.name}": decoding.server_env,
    }
    merged: dict[str, str] = {}
    owner: dict[str, str] = {}
    for level, variables in layers.items():
        for key, value in variables.items():
            if key in merged:
                raise ValueError(f"server_env key {key!r} is set by both {owner[key]} and {level}")
            merged[key] = value
            owner[key] = level
    return merged


def process_environment(env_overrides: dict[str, str], base: dict[str, str]) -> dict[str, str]:
    """The environment of the server process.

    When CUDA_HOME is set, its bin/ comes first on PATH: vLLM treats FlashInfer as unavailable
    unless `nvcc` is on PATH (vllm.utils.flashinfer.has_flashinfer), and CUDA_HOME alone is not enough.
    """
    if "PATH" in env_overrides:
        raise ValueError("PATH is derived from CUDA_HOME; do not set it in server_env")
    environment = {**base, **env_overrides}
    cuda_home = env_overrides.get("CUDA_HOME")
    if cuda_home:
        environment["PATH"] = os.pathsep.join(part for part in (f"{cuda_home}/bin", base.get("PATH", "")) if part)
    return environment


def gpu_memory_used_mib() -> list[int]:
    if shutil.which("nvidia-smi") is None:
        return []
    result = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
        timeout=30,
        check=True,
    )
    return [int(line) for line in result.stdout.split() if line.strip()]


def _port_in_use(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(1.0)
        return sock.connect_ex((host, port)) == 0


def _wait_until_ready(proc: subprocess.Popen, base_url: str, model: str, timeout_s: float, log_path: Path) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise ServerStartupError(f"server exited with code {proc.returncode} while starting; see {log_path}")
        try:
            response = requests.get(f"{base_url}/models", timeout=5)
            if response.ok and model in {entry.get("id") for entry in response.json().get("data", [])}:
                return
        except (requests.RequestException, ValueError):
            pass
        time.sleep(5)
    raise ServerStartupError(f"server not ready after {timeout_s:.0f}s; see {log_path}")


def _stop(proc: subprocess.Popen, timeout_s: float) -> None:
    if proc.poll() is not None:
        return
    for sig, wait_s in ((signal.SIGTERM, timeout_s), (signal.SIGKILL, 30.0)):
        with contextlib.suppress(ProcessLookupError):
            os.killpg(proc.pid, sig)
        try:
            proc.wait(timeout=wait_s)
            return
        except subprocess.TimeoutExpired:
            log.warning("server pid %d did not exit after %s; escalating", proc.pid, sig.name)
    raise RuntimeError(f"server pid {proc.pid} survived SIGKILL")


def _wait_gpu_released(timeout_s: float, threshold_mib: int) -> None:
    deadline = time.monotonic() + timeout_s
    used: list[int] = []
    while time.monotonic() < deadline:
        used = gpu_memory_used_mib()
        if all(value < threshold_mib for value in used):
            return
        time.sleep(3)
    log.error("GPU memory still in use after server shutdown: %s MiB", used)


@contextlib.contextmanager
def gpu_lock(path: str) -> Iterator[None]:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a+") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError(f"another local run holds the GPU lock {path}") from None
        handle.seek(0)
        handle.truncate()
        handle.write(json.dumps({"pid": os.getpid(), "since": time.time()}))
        handle.flush()
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


@contextlib.contextmanager
def serve(spec: JudgeSpec, decoding: DecodingSpec, runtime: RuntimeSpec, log_dir: Path) -> Iterator[str]:
    """Yield the /v1 base URL for the judge, starting and stopping a local server when needed."""
    if spec.runtime not in LOCAL_RUNTIMES:
        yield str(spec.base_url).rstrip("/")
        return
    if not Path(str(spec.model_dir)).is_dir():
        raise FileNotFoundError(f"model directory not found: {spec.model_dir}")
    if not os.access(server_executable(spec), os.X_OK):
        raise FileNotFoundError(f"server executable not found: {server_executable(spec)}")
    command = build_server_command(spec, decoding, runtime)
    env_overrides = server_environment(spec, decoding, runtime)
    for key, value in env_overrides.items():
        if key.endswith(("_CACHE_DIR", "_CACHE_ROOT", "_CACHE_HOME", "_WORKSPACE_BASE")) or key in (
            "TMPDIR",
            "HF_HOME",
        ):
            Path(value).mkdir(parents=True, exist_ok=True)
    with gpu_lock(runtime.gpu_lock_file):
        if _port_in_use(runtime.host, runtime.port):
            raise ServerStartupError(f"port {runtime.host}:{runtime.port} is already in use")
        log_dir.mkdir(parents=True, exist_ok=True)
        log_path = log_dir / "server.log"
        environment = process_environment(env_overrides, dict(os.environ))
        (log_dir / "server_command.json").write_text(
            json.dumps({"argv": command, "env_overrides": env_overrides, "PATH": environment.get("PATH")}, indent=2)
            + "\n",
            encoding="utf-8",
        )
        base_url = f"http://{runtime.host}:{runtime.port}/v1"
        with open(log_path, "ab") as log_handle:
            log.info("starting %s server for %s (%s): %s", spec.runtime, spec.key, decoding.name, " ".join(command))
            proc = subprocess.Popen(
                command,
                stdout=log_handle,
                stderr=subprocess.STDOUT,
                env=environment,
                start_new_session=True,
            )
            try:
                started = time.monotonic()
                _wait_until_ready(proc, base_url, spec.model, runtime.startup_timeout_s, log_path)
                log.info("server ready after %.0fs", time.monotonic() - started)
                yield base_url
            finally:
                _stop(proc, runtime.shutdown_timeout_s)
                _wait_gpu_released(runtime.gpu_release_timeout_s, runtime.gpu_release_threshold_mib)
