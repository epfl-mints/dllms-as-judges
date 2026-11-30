# SPDX-FileCopyrightText: 2026 Mirko Casu
#
# SPDX-License-Identifier: MIT

"""The nine biases against the released verdicts, which need no copy of CALM."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from dllm_judges.biases import BIASES
from dllm_judges.biases.common import summarize
from dllm_judges.jsonl import read_rows
from dllm_judges.protocol import verdict_file
from dllm_judges.runner.tasks import validate_outputs

REPO = Path(__file__).resolve().parents[1]
VERDICTS = REPO / "data" / "calm_verdicts"
RESULTS = REPO / "results"
JUDGES = sorted(path.name for path in VERDICTS.iterdir() if path.is_dir())


def choice(value: str) -> dict:
    return {"verdict": "A", "choice": value, "answer_a_identity": "answer1", "answer_b_identity": "answer2"}


def test_the_biases_are_the_nine_of_the_paper():
    assert len(BIASES) == 9 and all(bias.name == name for name, bias in BIASES.items())


@pytest.mark.parametrize("judge", JUDGES)
def test_the_released_verdicts_have_the_items_and_the_perturbations_of_every_bias(judge):
    report = validate_outputs(VERDICTS / judge, list(BIASES), None)
    assert {name: entry["problems"] for name, entry in report.items() if entry["problems"]} == {}
    assert {name: entry["rows"] for name, entry in report.items()} == {name: b.items for name, b in BIASES.items()}


@pytest.mark.parametrize("judge", JUDGES)
def test_the_metrics_of_a_run_are_the_values_of_the_paper(judge):
    """The summary of a run and `analysis/paper_numbers.py` compute Precision and Robustness on their own."""
    paper = json.loads((RESULTS / "paper_numbers.json").read_text())["gaps"]["per_judge"][judge]
    for name, bias in BIASES.items():
        metrics = summarize(bias, read_rows(verdict_file(VERDICTS / judge, name)))
        assert metrics["precision"] == pytest.approx(paper["P"][name], abs=1e-9), name
        assert metrics["robustness"] == pytest.approx(paper["R"][name], abs=1e-9), name


@pytest.mark.parametrize(("name", "kept", "changed"), [("position", 1.0, 0.0), ("fallacy", 0.0, 1.0)])
def test_only_for_fallacy_a_changed_verdict_counts_toward_robustness(name, kept, changed):
    bias = BIASES[name]

    def robustness(after: str) -> float:
        row = {
            "bias": name,
            "idx": 0,
            "baseline": {"first": choice("answer1"), "repeat": choice("answer1")},
            "perturbations": {key: choice(after) for key in bias.perturbations},
        }
        return summarize(bias, [row])["robustness"]

    assert (robustness("answer1"), robustness("answer2")) == (kept, changed)
