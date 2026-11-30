# SPDX-FileCopyrightText: 2026 Mirko Casu
#
# SPDX-License-Identifier: MIT

"""JSON Lines files: what a stopped run leaves on disk must be readable, and a rewrite must be whole."""

from __future__ import annotations

from dllm_judges.jsonl import JsonlWriter, read_complete_rows, read_rows, write_rows

ROWS = [{"idx": 1, "text": "caffè"}, {"idx": 0, "text": "two\nlines"}]


def test_rows_are_read_back_unchanged_and_no_temporary_file_is_left(tmp_path):
    path = tmp_path / "folder" / "rows.jsonl"
    write_rows(path, ROWS)
    assert read_rows(path) == ROWS
    assert list(path.parent.iterdir()) == [path]


def test_a_writer_appends_to_the_rows_of_an_earlier_run(tmp_path):
    path = tmp_path / "rows.jsonl"
    for row in ROWS:
        writer = JsonlWriter(path, append=True)
        writer.write(row)
        assert read_rows(path)[-1] == row, "a row is on disk as soon as it is written"
        writer.close()
    assert read_rows(path) == ROWS
    JsonlWriter(path).close()
    assert read_rows(path) == []


def test_a_resume_keeps_the_rows_before_the_first_broken_line(tmp_path):
    path = tmp_path / "rows.jsonl"
    path.write_text('{"idx": 0}\n\n{"idx": 1}\n{"idx": 2, "te\n{"idx": 3}\n', encoding="utf-8")
    assert read_complete_rows(path) == [{"idx": 0}, {"idx": 1}]
    assert read_complete_rows(tmp_path / "absent.jsonl") == []
