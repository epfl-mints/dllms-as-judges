# SPDX-FileCopyrightText: 2026 Mirko Casu
#
# SPDX-License-Identifier: MIT

"""The scoring repair rewrites the scores.jsonl of a finished run, so its final step is tested on its own."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

from dllm_judges.jsonl import read_rows, write_rows

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "repair_scores.py"


def load_script():
    spec = importlib.util.spec_from_file_location("repair_scores", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


repair = load_script()
CELLS = {(0, "m1"), (0, "m2"), (1, "m1"), (1, "m2")}


def cell(idx: int, model: str, score) -> dict:
    return {"idx": idx, "completion_model": model, "judge_model": "j", "score": score}


def repaired_run(tmp_path: Path, rows: list[dict]) -> Path:
    """A run after the score call of the repair, with the original metadata in before/ and the new ones in place."""
    before = tmp_path / "repairs" / "S" / "before"
    (before / "server").mkdir(parents=True)
    (before / "server" / "server.log").write_text("original")
    original = {
        "judge": "j",
        "status": "completed_with_errors",
        "scored": 3,
        "seconds": 9.0,
        "unreadable": [{"idx": 1, "completion_model": "m2"}],
    }
    (before / "summary.json").write_text(json.dumps(original))
    (tmp_path / "server").mkdir()
    (tmp_path / "server" / "server.log").write_text("repair")
    (tmp_path / "summary.json").write_text(json.dumps({"status": "completed", "seconds": 1.0}))
    (tmp_path / "raw").mkdir()
    (tmp_path / "raw" / "score.jsonl").write_text("{}\n" * 6)
    write_rows(tmp_path / "scores.jsonl", rows)
    return tmp_path


def test_finalize_restores_sorts_and_records(tmp_path):
    rows = [cell(1, "m2", 7), cell(1, "m1", 5), cell(0, "m2", 5), cell(0, "m1", 5)]
    run = repaired_run(tmp_path, rows)
    summary = repair.finalize(run, "S", 2, [{"idx": 1, "completion_model": "m2"}], 4, CELLS)

    assert summary["status"] == "completed" and summary["scored"] == 4 and summary["unreadable"] == []
    assert summary["seconds"] == 9.0
    assert (run / "server" / "server.log").read_text() == "original"
    assert (run / "repairs" / "S" / "repair" / "server" / "server.log").read_text() == "repair"
    assert [(r["idx"], r["completion_model"]) for r in read_rows(run / "scores.jsonl")] == sorted(CELLS)
    entry = summary["repairs"][-1]
    assert (
        entry["raw_calls_added"] == 2 and entry["repair_run_status"] == "completed" and entry["still_unreadable"] == []
    )
    assert json.loads((run / "repairs" / "S" / "repair.json").read_text()) == entry


def test_finalize_flags_missing_and_duplicate_cells(tmp_path):
    rows = [cell(0, "m1", 5), cell(0, "m1", 6), cell(0, "m2", 5), cell(1, "m1", None)]
    summary = repair.finalize(repaired_run(tmp_path, rows), "S", 2, [], 4, CELLS)

    assert summary["status"] == "completed_with_errors"
    assert summary["duplicate_cells"] == [[0, "m1"]]
    assert {(u["idx"], u["completion_model"]) for u in summary["unreadable"]} == {(1, "m1"), (1, "m2")}
