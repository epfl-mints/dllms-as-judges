# SPDX-FileCopyrightText: 2026 Mirko Casu
#
# SPDX-License-Identifier: MIT

"""What the repair scripts share: the record of a repair in `repairs/<stamp>/`, the count of the
raw calls of a run, the order of the rows of a file and the checks in the summary.

A repair keeps what it changes in `repairs/<stamp>/before/` and what the repair run wrote in
`repairs/<stamp>/repair/`.
"""

from __future__ import annotations

import shutil
from collections.abc import Callable, Iterable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ..jsonl import read_rows, write_rows


def new_stamp() -> str:
    return datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")


def record_dir(run_dir: Path, stamp: str) -> Path:
    return run_dir / "repairs" / stamp


def raw_calls(run_dir: Path) -> int:
    """The requests that the run has logged in `raw/` so far."""
    calls = 0
    for path in (run_dir / "raw").glob("*.jsonl"):
        with path.open(encoding="utf-8") as handle:
            calls += sum(1 for _ in handle)
    return calls


def copy_any(source: Path, target: Path) -> None:
    """Copy a file or a folder. A source that does not exist is skipped."""
    target.parent.mkdir(parents=True, exist_ok=True)
    if source.is_dir():
        shutil.copytree(source, target)
    elif source.exists():
        shutil.copy2(source, target)


def back_up(run_dir: Path, stamp: str, names: Iterable[str]) -> Path:
    """Copy the files and folders `names` of the run to `repairs/<stamp>/before/`."""
    before = record_dir(run_dir, stamp) / "before"
    if before.exists():
        raise SystemExit(f"{before} already exists")
    for name in names:
        copy_any(run_dir / name, before / name)
    return before


def restore(run_dir: Path, stamp: str, names: Iterable[str]) -> None:
    """Move what the repair run wrote under `names` to `repairs/<stamp>/repair/` and put the
    originals back. A second call changes nothing."""
    before, repair = record_dir(run_dir, stamp) / "before", record_dir(run_dir, stamp) / "repair"
    for name in names:
        current, original = run_dir / name, before / name
        if current.exists() and not (repair / name).exists():
            repair.mkdir(parents=True, exist_ok=True)
            shutil.move(str(current), str(repair / name))
        if original.exists() and not current.exists():
            copy_any(original, current)


def record_validation(summary: dict, report: dict[str, dict]) -> None:
    """Put the checks of the verdict files, as `validate_outputs` reports them, into the summary of
    the run, with the biases that fail them and the status that follows."""
    for bias, entry in report.items():
        summary.setdefault("biases", {}).setdefault(bias, {})["validation"] = entry
    summary["failed_biases"] = sorted(bias for bias, entry in report.items() if entry["problems"])
    summary["status"] = "completed" if not summary["failed_biases"] else "completed_with_errors"


def by_idx(row: dict) -> int:
    return int(row["idx"])


def sort_rows(path: Path, key: Callable[[dict], Any] = by_idx) -> list[dict]:
    """Put the rows of a file in order and return them. The runner appends the rows it asks again at
    the end."""
    rows = read_rows(path)
    ordered = sorted(rows, key=key)
    if ordered != rows:
        write_rows(path, ordered)
    return ordered


def keep_rows(path: Path, keep: Callable[[dict], bool]) -> tuple[int, int]:
    """Remove the rows that `keep` rejects, so that the runner asks them again. Returns how many rows
    were removed and how many are left."""
    rows = read_rows(path)
    kept = [row for row in rows if keep(row)]
    write_rows(path, kept)
    return len(rows) - len(kept), len(kept)
