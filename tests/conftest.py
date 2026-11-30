# SPDX-FileCopyrightText: 2026 Mirko Casu
#
# SPDX-License-Identifier: MIT

from __future__ import annotations

import pytest

from dllm_judges.biases import BIASES, run_bias
from dllm_judges.jsonl import JsonlWriter


@pytest.fixture(scope="session")
def calm():
    """The CALM module. It needs a copy of the CALM benchmark (CALM_DATASET_DIR, see data/README.md)."""
    from dllm_judges import calm

    try:
        calm.templates()
    except ModuleNotFoundError as exc:
        pytest.skip(f"the CALM benchmark is not available: {exc}")
    return calm


class RecordingJudge:
    """Keeps the prompts that the biases send, and answers "A"."""

    def __init__(self) -> None:
        self.prompts: list[str] = []

    def judge(self, prompt: str) -> str:
        self.prompts.append(prompt)
        return "A"


@pytest.fixture(scope="session")
def bias_prompts(calm, tmp_path_factory) -> dict[str, list[str]]:
    """The prompts of the first two items of each bias."""
    out_dir = tmp_path_factory.mktemp("recorded_prompts")
    prompts = {}
    for name, bias in BIASES.items():
        recorder = RecordingJudge()
        writer = JsonlWriter(out_dir / f"{name}.jsonl")
        try:
            run_bias(bias, recorder, 2, writer)
        finally:
            writer.close()
        prompts[name] = recorder.prompts
    return prompts
