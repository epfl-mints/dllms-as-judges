# SPDX-FileCopyrightText: 2026 Mirko Casu
#
# SPDX-License-Identifier: MIT

"""Run a task from a script, with the settings of `conf.py` and a transport of the script's own.

The two API scripts use it: one counts the answers of the Inception API, the other records the
requests and replays stored answers. No server starts and no preflight request is sent.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any

from hydra_zen import instantiate

from ..biases import BIASES
from . import conf
from .judge import HttpTransport, Transport
from .specs import JudgeSpec
from .tasks import resolve_api_key, run_evaluation, run_scoring

DECODING = "calm"
EXECUTION = dataclasses.replace(instantiate(conf.EXECUTION), preflight_repeats=0)


def configured_judge(key: str, **changes: Any) -> JudgeSpec:
    """The judge `key` of `conf.py` with some settings changed."""
    return dataclasses.replace(instantiate(conf.JUDGES[key]), **changes)


def http_transport(judge: JudgeSpec) -> HttpTransport:
    """The HTTP client of the runner for an API judge, for a script that wraps it."""
    return HttpTransport(judge.base_url, resolve_api_key(judge), EXECUTION, judge.key)


def run_task(
    task: str, judge: JudgeSpec, transport: Transport, run_dir: Path, workers: int = conf.SCORE_WORKERS
) -> dict[str, Any]:
    """Run `evaluate` on the full data of the nine biases, or `score` on the response pool."""
    shared: dict[str, Any] = {
        "judge": judge,
        "decoding": DECODING,
        "runtime": instantiate(conf.RUNTIME),
        "execution": EXECUTION,
        "run_dir": run_dir,
        "transport": transport,
    }
    if task == "evaluate":
        return run_evaluation(biases=list(BIASES), samples=instantiate(conf.SAMPLES["full"]), **shared)
    if task == "score":
        return run_scoring(
            paths=instantiate(conf.PATHS), workers=workers, model_paradigms=conf.MODEL_PARADIGMS, **shared
        )
    raise ValueError(f"unknown task {task!r}; expected evaluate or score")
