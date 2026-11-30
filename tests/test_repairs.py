# SPDX-FileCopyrightText: 2026 Mirko Casu
#
# SPDX-License-Identifier: MIT

"""What the repair scripts share: the copies of a repair, the order of the rows and the count of raw calls."""

from __future__ import annotations

import pytest

from dllm_judges.jsonl import read_rows, write_rows
from dllm_judges.runner.repairs import back_up, keep_rows, raw_calls, record_validation, restore, sort_rows


def run_folder(tmp_path):
    run_dir = tmp_path / "run"
    (run_dir / "server").mkdir(parents=True)
    (run_dir / "server" / "server.log").write_text("original")
    (run_dir / "summary.json").write_text("original")
    return run_dir


def test_a_repair_keeps_the_originals_and_what_the_repair_run_wrote(tmp_path):
    run_dir = run_folder(tmp_path)
    names = ["server", "summary.json", "absent.json"]
    before = back_up(run_dir, "S", names)
    assert sorted(path.name for path in before.iterdir()) == ["server", "summary.json"]
    (run_dir / "server" / "server.log").write_text("repair")
    (run_dir / "summary.json").write_text("repair")

    restore(run_dir, "S", names)
    repair = run_dir / "repairs" / "S" / "repair"
    assert (run_dir / "summary.json").read_text() == (run_dir / "server" / "server.log").read_text() == "original"
    assert (repair / "summary.json").read_text() == (repair / "server" / "server.log").read_text() == "repair"

    restore(run_dir, "S", names)
    assert (run_dir / "summary.json").read_text() == "original" and (repair / "summary.json").read_text() == "repair"


def test_a_second_backup_with_the_same_stamp_is_refused(tmp_path):
    run_dir = run_folder(tmp_path)
    back_up(run_dir, "S", ["summary.json"])
    with pytest.raises(SystemExit):
        back_up(run_dir, "S", ["summary.json"])


def test_rows_are_removed_then_sorted_back_into_order(tmp_path):
    path = tmp_path / "rows.jsonl"
    write_rows(path, [{"idx": 0}, {"idx": 1, "bad": True}, {"idx": 2}])
    assert keep_rows(path, lambda row: not row.get("bad")) == (1, 2)
    write_rows(path, [*read_rows(path), {"idx": 1}])
    assert [row["idx"] for row in sort_rows(path)] == [0, 1, 2] == [row["idx"] for row in read_rows(path)]
    unchanged = path.read_bytes()
    sort_rows(path)
    assert path.read_bytes() == unchanged


def test_raw_calls_counts_the_lines_of_every_stream(tmp_path):
    assert raw_calls(tmp_path) == 0
    (tmp_path / "raw").mkdir()
    (tmp_path / "raw" / "position.jsonl").write_text("{}\n{}\n")
    (tmp_path / "raw" / "preflight.jsonl").write_text("{}\n")
    assert raw_calls(tmp_path) == 3


def test_the_checks_of_the_verdict_files_set_the_status_of_the_summary():
    summary = {"status": "completed", "biases": {"position": {"rows": 3, "validation": {"problems": ["old"]}}}}
    record_validation(summary, {"position": {"problems": []}, "fallacy": {"problems": ["corrupt JSON on line 2"]}})
    assert (summary["failed_biases"], summary["status"]) == (["fallacy"], "completed_with_errors")
    assert summary["biases"]["position"] == {"rows": 3, "validation": {"problems": []}}
    record_validation(summary, {"position": {"problems": []}, "fallacy": {"problems": []}})
    assert (summary["failed_biases"], summary["status"]) == ([], "completed")
