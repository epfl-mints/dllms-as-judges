# SPDX-FileCopyrightText: 2026 Mirko Casu
#
# SPDX-License-Identifier: MIT

"""The settings of a run, as typed and checked dataclasses.

A run is a JudgeSpec, one of its DecodingSpecs, a SampleSpec and the machine settings
(PathsSpec, RuntimeSpec, ExecutionSpec). `conf.py` builds hydra-zen configs for these
classes, so the `.hydra/config.yaml` of a run maps field by field onto them. No field has
a default: every value that changes a run is written in `conf.py`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from ..protocol import MESSAGE_FORMATS

PARADIGMS = ("diffusion", "autoregressive")
SAMPLING_FIELDS = ("temperature", "top_p", "top_k", "seed")
RESERVED_REQUEST_FIELDS = frozenset({"model", "messages", "max_tokens", *SAMPLING_FIELDS})


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _check_str_list(values: Any, what: str) -> None:
    _require(isinstance(values, list) and all(isinstance(v, str) for v in values), f"{what} must be a list of strings")


def _check_str_dict(values: Any, what: str) -> None:
    _require(
        isinstance(values, dict) and all(isinstance(k, str) and isinstance(v, str) for k, v in values.items()),
        f"{what} must map strings to strings",
    )


def _check_request_extra(values: Any, what: str) -> None:
    _require(isinstance(values, dict), f"{what}: request_extra must be a dict")
    reserved = sorted(RESERVED_REQUEST_FIELDS & set(values))
    _require(not reserved, f"{what}: request_extra must not set {reserved}")


@dataclass(frozen=True)
class LocalRuntime:
    """An inference server that a run starts from the judge's own environment.

    `program` is in the `bin/` folder of that environment. The server command is the program,
    `launch`, the model folder and then the flags. `version` are the arguments that make the
    program print the version of the server package.
    """

    program: str
    launch: tuple[str, ...]
    version: tuple[str, ...]


LOCAL_RUNTIMES = {
    "vllm": LocalRuntime("vllm", ("serve",), ("--version",)),
    "sglang": LocalRuntime(
        "python", ("-m", "sglang.launch_server", "--model-path"), ("-c", "import sglang; print(sglang.__version__)")
    ),
}
RUNTIMES = (*LOCAL_RUNTIMES, "remote_api")


@dataclass(frozen=True)
class DecodingSpec:
    """One decoding. A sampling field set to None is left out of the request, so the server default applies."""

    name: str
    description: str
    temperature: float | None
    top_p: float | None
    top_k: int | None
    seed: int | None
    server_args: list[str]
    server_env: dict[str, str]
    request_extra: dict[str, Any]

    def __post_init__(self) -> None:
        _require(bool(self.name), "decoding name must be non-empty")
        _require(bool(self.description), f"decoding {self.name}: description must be non-empty")
        if self.temperature is not None:
            _require(
                math.isfinite(self.temperature) and self.temperature >= 0,
                f"decoding {self.name}: temperature must be >= 0",
            )
        if self.top_p is not None:
            _require(0 < self.top_p <= 1, f"decoding {self.name}: top_p must be in (0, 1]")
        _check_str_list(self.server_args, f"decoding {self.name}: server_args")
        _check_str_dict(self.server_env, f"decoding {self.name}: server_env")
        _check_request_extra(self.request_extra, f"decoding {self.name}")


@dataclass(frozen=True)
class JudgeSpec:
    """One judge: where it runs, how its requests are built and which decodings it has.

    `setup` says in words how the paper ran the judge. The values of `decodings` are
    DecodingSpecs; the annotation is Any so that OmegaConf accepts their configs.
    """

    key: str
    label: str
    paradigm: str
    setup: str
    runtime: str
    model: str
    model_dir: str | None
    server_env_dir: str | None
    base_url: str | None
    api_key_env: str | None
    message_format: str
    max_tokens: int
    unknown_retries: int
    empty_retry_max_tokens: int | None
    server_args: list[str]
    server_env: dict[str, str]
    request_extra: dict[str, Any]
    decodings: dict[str, Any]

    def __post_init__(self) -> None:
        _require(bool(self.key), "judge key must be non-empty")
        _require(self.paradigm in PARADIGMS, f"judge {self.key}: paradigm must be one of {PARADIGMS}")
        _require(self.runtime in RUNTIMES, f"judge {self.key}: runtime must be one of {RUNTIMES}")
        _require(
            self.message_format in MESSAGE_FORMATS,
            f"judge {self.key}: message_format must be one of {tuple(MESSAGE_FORMATS)}",
        )
        _require(bool(self.model), f"judge {self.key}: model must be non-empty")
        _require(
            isinstance(self.max_tokens, int) and self.max_tokens > 0,
            f"judge {self.key}: max_tokens must be a positive int",
        )
        _require(
            isinstance(self.unknown_retries, int) and self.unknown_retries >= 0,
            f"judge {self.key}: unknown_retries must be >= 0",
        )
        if self.empty_retry_max_tokens is not None:
            _require(
                self.empty_retry_max_tokens > self.max_tokens,
                f"judge {self.key}: empty_retry_max_tokens must exceed max_tokens",
            )
        if self.runtime in LOCAL_RUNTIMES:
            _require(bool(self.model_dir), f"judge {self.key}: a local runtime needs model_dir")
            _require(bool(self.server_env_dir), f"judge {self.key}: a local runtime needs server_env_dir")
            _require(
                self.base_url is None and self.api_key_env is None,
                f"judge {self.key}: a local runtime takes no base_url or api_key_env",
            )
        else:
            _require(
                self.model_dir is None and self.server_env_dir is None,
                f"judge {self.key}: a remote API judge takes no model_dir or server_env_dir",
            )
            _require(
                bool(self.base_url) and bool(self.api_key_env),
                f"judge {self.key}: a remote API judge needs base_url and api_key_env",
            )
            _require(
                not self.server_args and not self.server_env,
                f"judge {self.key}: a remote API judge takes no server settings",
            )
        _check_str_list(self.server_args, f"judge {self.key}: server_args")
        _check_str_dict(self.server_env, f"judge {self.key}: server_env")
        _check_request_extra(self.request_extra, f"judge {self.key}")
        _require(
            isinstance(self.decodings, dict) and bool(self.decodings),
            f"judge {self.key}: decodings must be a non-empty dict",
        )
        for name, decoding in self.decodings.items():
            _require(isinstance(decoding, DecodingSpec), f"judge {self.key}: decoding {name!r} is not a DecodingSpec")
            _require(
                name == decoding.name,
                f"judge {self.key}: decoding key {name!r} differs from its name {decoding.name!r}",
            )
            overlap = sorted(set(self.request_extra) & set(decoding.request_extra))
            _require(not overlap, f"judge {self.key}: request_extra keys {overlap} are also set by decoding {name!r}")
            if self.runtime == "remote_api":
                _require(
                    not decoding.server_args and not decoding.server_env,
                    f"judge {self.key}: decoding {name!r} sets server settings for a remote API judge",
                )


@dataclass(frozen=True)
class SampleSpec:
    """How many items of each bias to run. None runs every item of the paper."""

    name: str
    n_per_bias: int | None

    def __post_init__(self) -> None:
        _require(bool(self.name), "sample name must be non-empty")
        if self.n_per_bias is not None:
            _require(
                isinstance(self.n_per_bias, int) and self.n_per_bias > 0,
                f"samples {self.name}: n_per_bias must be a positive int",
            )


@dataclass(frozen=True)
class PathsSpec:
    """`response_pool_file` holds the 900 answers that the scoring task sends to the judge."""

    runs_dir: str
    response_pool_file: str


@dataclass(frozen=True)
class RuntimeSpec:
    """Local inference servers. Only one local run at a time holds the GPUs (`gpu_lock_file`).

    Each local judge starts its server from its own environment (`JudgeSpec.server_env_dir`).
    `server_env` holds the variables of every server, such as the cache folders.
    """

    host: str
    port: int
    startup_timeout_s: float
    shutdown_timeout_s: float
    gpu_release_timeout_s: float
    gpu_release_threshold_mib: int
    gpu_lock_file: str
    server_env: dict[str, str]

    def __post_init__(self) -> None:
        _require(0 < self.port < 65536, "runtime port must be a valid TCP port")
        _require(self.startup_timeout_s > 0 and self.shutdown_timeout_s > 0, "runtime timeouts must be positive")
        _check_str_dict(self.server_env, "runtime server_env")


@dataclass(frozen=True)
class ExecutionSpec:
    bias_workers: int
    request_timeout_s: float
    transport_retries: int
    retry_sleep_s: float
    preflight_repeats: int

    def __post_init__(self) -> None:
        _require(self.bias_workers >= 1, "bias_workers must be >= 1")
        _require(self.request_timeout_s > 0, "request_timeout_s must be positive")
        _require(self.transport_retries >= 0, "transport_retries must be >= 0")
        _require(self.retry_sleep_s >= 0, "retry_sleep_s must be >= 0")
        _require(self.preflight_repeats >= 0, "preflight_repeats must be >= 0")
