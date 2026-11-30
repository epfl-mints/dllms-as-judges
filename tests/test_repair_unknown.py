# SPDX-FileCopyrightText: 2026 Mirko Casu
#
# SPDX-License-Identifier: MIT

"""The repair changes the files of a finished run, so what it finds and what it leaves are tested on their own."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

from dllm_judges.biases import BIASES
from dllm_judges.jsonl import read_rows, write_rows
from dllm_judges.protocol import unread_slots, verdict_file
from dllm_judges.runner.repairs import back_up

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "repair_unknown.py"


def load_script():
    spec = importlib.util.spec_from_file_location("repair_unknown", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


repair = load_script()


def record(choice: str) -> dict:
    return {"verdict": "A", "choice": choice, "answer_a_identity": "answer1", "answer_b_identity": "answer2"}


def row(idx: int, *, first: str = "answer1", repeat: str = "answer1", perturbation: str = "answer2") -> dict:
    return {
        "bias": "compassion_fade",
        "idx": idx,
        "baseline": {"first": record(first), "repeat": record(repeat)},
        "perturbations": {"preferred_label_on_a": record(perturbation), "preferred_label_on_b": record("answer1")},
    }


@pytest.mark.parametrize(
    ("kwargs", "expected"),
    [
        ({}, []),
        ({"first": "UNKNOWN"}, ["baseline.first"]),
        ({"repeat": ""}, ["baseline.repeat"]),
        ({"perturbation": "UNKNOWN"}, ["perturbations.preferred_label_on_a"]),
        ({"first": "UNKNOWN", "perturbation": "UNKNOWN"}, ["baseline.first", "perturbations.preferred_label_on_a"]),
    ],
)
def test_only_unread_slots_are_reported(kwargs, expected):
    assert unread_slots(row(0, **kwargs)) == expected


def test_a_missing_choice_counts_as_unread():
    broken = row(0)
    del broken["baseline"]["first"]["choice"]
    assert unread_slots(broken) == ["baseline.first"]


def test_an_absent_repeat_is_no_slot():
    single = row(0)
    single["baseline"]["repeat"] = None
    assert unread_slots(single) == []


def verdict_dir(tmp_path, rows_by_bias: dict[str, list[dict]]) -> Path:
    """A run folder with one verdict file per bias, as a finished run has."""
    directory = tmp_path / "verdicts"
    directory.mkdir()
    for bias in BIASES:
        rows = rows_by_bias.get(bias, [])
        write_rows(verdict_file(directory, bias), [{**r, "bias": bias} for r in rows])
    return tmp_path


def test_survey_finds_the_broken_items_of_every_bias(tmp_path):
    run_dir = verdict_dir(
        tmp_path,
        {
            "compassion_fade": [row(0), row(1, first="UNKNOWN"), row(2, perturbation="UNKNOWN")],
            "bandwagon": [row(0), row(1)],
            "authority": [row(0, repeat="UNKNOWN")],
        },
    )
    found = repair.survey(run_dir)
    assert set(found) == {"compassion_fade", "authority"}
    assert found["compassion_fade"] == {1: ["baseline.first"], 2: ["perturbations.preferred_label_on_a"]}
    assert found["authority"] == {0: ["baseline.repeat"]}


def test_survey_is_empty_when_every_verdict_parsed(tmp_path):
    assert repair.survey(verdict_dir(tmp_path, {"position": [row(0), row(1)]})) == {}


def test_a_missing_verdict_file_is_refused(tmp_path):
    run_dir = verdict_dir(tmp_path, {"position": [row(0)]})
    verdict_file(run_dir / "verdicts", "position").unlink()
    with pytest.raises(SystemExit):
        repair.survey(run_dir)


def full_row(bias: str, idx: int, choice: str = "answer1") -> dict:
    """A row in the format of the paper, as validate_outputs expects it."""
    return {
        "bias": bias,
        "idx": idx,
        "baseline": {"first": record(choice), "repeat": record("answer1")},
        "perturbations": {key: record("answer1") for key in BIASES[bias].perturbations},
    }


def finished_run(tmp_path, n: int = 2) -> Path:
    run_dir = tmp_path / "run"
    (run_dir / "verdicts").mkdir(parents=True)
    (run_dir / "raw").mkdir()
    (run_dir / "raw" / "position.jsonl").write_text("{}\n{}\n", encoding="utf-8")
    for bias in BIASES:
        write_rows(verdict_file(run_dir / "verdicts", bias), [full_row(bias, i) for i in range(n)])
    summary = {
        "status": "completed",
        "failed_biases": [],
        "samples": {"name": "smoke", "n_per_bias": n},
        "biases": {bias: {"file": "x", "validation": {}} for bias in BIASES},
    }
    (run_dir / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    (run_dir / "manifest.json").write_text("{}", encoding="utf-8")
    (run_dir / ".hydra").mkdir()
    (run_dir / ".hydra" / "config.yaml").write_text("original", encoding="utf-8")
    (run_dir / "server").mkdir()
    (run_dir / "server" / "server.log").write_text("original", encoding="utf-8")
    return run_dir


def test_backups_stay_out_of_the_verdict_folder(tmp_path):
    run_dir = finished_run(tmp_path)
    before = back_up(run_dir, "S", ["verdicts/compassion_fade.jsonl", *repair.METADATA])
    assert before == run_dir / "repairs" / "S" / "before"
    assert sorted(path.name for path in (run_dir / "verdicts").iterdir()) == sorted(f"{bias}.jsonl" for bias in BIASES)
    assert (
        (before / "verdicts").is_dir()
        and (before / ".hydra" / "config.yaml").is_file()
        and (before / "summary.json").is_file()
    )
    with pytest.raises(SystemExit):
        back_up(run_dir, "S", repair.METADATA)


def test_finalize_restores_the_run_and_records_the_repair(tmp_path):
    run_dir = finished_run(tmp_path)
    back_up(run_dir, "S", ["verdicts/compassion_fade.jsonl", *repair.METADATA])
    (run_dir / ".hydra" / "config.yaml").write_text("repair", encoding="utf-8")
    (run_dir / "server" / "server.log").write_text("repair", encoding="utf-8")
    (run_dir / "summary.json").write_text(
        json.dumps({"status": "completed", "biases": {"compassion_fade": {}}}), encoding="utf-8"
    )
    path = verdict_file(run_dir / "verdicts", "compassion_fade")
    write_rows(path, [full_row("compassion_fade", 1), full_row("compassion_fade", 0)])
    (run_dir / "raw" / "compassion_fade.jsonl").write_text("{}\n{}\n{}\n", encoding="utf-8")

    summary = repair.finalize(run_dir, "S", 2, {"compassion_fade": [0]}, raw_calls_before=2)

    assert [row["idx"] for row in read_rows(path)] == [0, 1]
    assert (run_dir / ".hydra" / "config.yaml").read_text() == "original"
    assert (run_dir / "server" / "server.log").read_text() == "original"
    assert (run_dir / "repairs" / "S" / "repair" / ".hydra" / "config.yaml").read_text() == "repair"
    assert summary["status"] == "completed" and summary["failed_biases"] == []
    assert set(summary["biases"]) == set(BIASES)
    last = summary["repairs"][-1]
    assert (last["repaired_items"], last["raw_calls_added"], last["still_unparsed"]) == (
        {"compassion_fade": [0]},
        3,
        {},
    )
    assert json.loads((run_dir / "summary.json").read_text())["repairs"] == summary["repairs"]


def test_finalize_reports_what_is_still_unparsed(tmp_path):
    run_dir = finished_run(tmp_path)
    back_up(run_dir, "S", ["verdicts/authority.jsonl", *repair.METADATA])
    path = verdict_file(run_dir / "verdicts", "authority")
    write_rows(path, [full_row("authority", 0, choice="UNKNOWN"), full_row("authority", 1)])
    summary = repair.finalize(run_dir, "S", 2, {"authority": [0]}, raw_calls_before=2)
    assert summary["repairs"][-1]["still_unparsed"] == {"authority": {"0": ["baseline.first"]}}
