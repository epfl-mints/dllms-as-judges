#!/usr/bin/env python3

# SPDX-FileCopyrightText: 2026 Mirko Casu
#
# SPDX-License-Identifier: MIT

"""Ask again the cells of a finished scoring run that hold a score that could not be read.

This does for scores what repair_unknown.py does for verdicts:

1. It copies the run's scores.jsonl, summary.json, manifest.json and server/ to
   repairs/<stamp>/before/.
2. It removes the rows with no score from scores.jsonl.
3. It runs `dllm_judges.runner.score` again with a higher `judge.unknown_retries`. The
   runner resumes cell by cell, so it asks only the removed cells and appends them. The
   decoding stays the same.
4. The final step moves the server/ folder of the repair to repairs/<stamp>/repair/ and
   puts the original back. It sorts scores.jsonl by (idx, completion_model) and adds the
   new counts and a `repairs` entry to the original summary.

    python scripts/repair_scores.py --judge llada21flash --dry-run
    python scripts/repair_scores.py --judge llada21flash
    python scripts/repair_scores.py --judge llada21flash --response-pool path/to/response_pool.jsonl
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from dllm_judges.jsonl import read_rows
from dllm_judges.paths import REPO_ROOT
from dllm_judges.response_pool import cell, load_response_pool
from dllm_judges.runner import conf
from dllm_judges.runner.manifest import write_json
from dllm_judges.runner.repairs import back_up, keep_rows, new_stamp, raw_calls, record_dir, restore, sort_rows
from dllm_judges.runner.tasks import SCORE_FILE, has_score

METADATA = (SCORE_FILE, "summary.json", "manifest.json", "server")


def finalize(
    run_dir: Path, stamp: str, retries: int, repaired: list[dict], raw_calls_before: int, cells: set[tuple[int, str]]
) -> dict:
    record = record_dir(run_dir, stamp)
    original = json.loads((record / "before" / "summary.json").read_text())
    current_summary = json.loads((run_dir / "summary.json").read_text())
    restore(run_dir, stamp, ("server", "summary.json"))
    ordered = sort_rows(run_dir / SCORE_FILE, key=cell)

    keys = [cell(row) for row in ordered]
    duplicates = sorted({key for key in keys if keys.count(key) > 1})
    scored = {cell(row) for row in ordered if has_score(row)}
    missing = sorted(cells - scored)
    foreign = sorted({str(row.get("judge_model")) for row in ordered} - {original["judge"]})

    summary = dict(original)
    summary.update(
        {
            "scored": len(scored),
            "rows": len(ordered),
            "duplicate_cells": [list(key) for key in duplicates],
            "unreadable": [{"idx": idx, "completion_model": model} for idx, model in missing],
            "foreign_judges_in_file": foreign,
            "status": "completed"
            if not missing and not foreign and not duplicates and len(ordered) == len(cells)
            else "completed_with_errors",
        }
    )
    entry = {
        "stamp": stamp,
        "unknown_retries": retries,
        "repaired_cells": repaired,
        "raw_calls_added": raw_calls(run_dir) - raw_calls_before,
        "repair_run_status": current_summary.get("status"),
        "still_unreadable": summary["unreadable"],
        "record": str(record.relative_to(run_dir)),
    }
    summary["repairs"] = [*original.get("repairs", []), entry]
    write_json(run_dir / "summary.json", summary)
    write_json(record / "repair.json", entry)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--judge", required=True)
    parser.add_argument("--decoding", default="calm")
    parser.add_argument("--retries", type=int, default=2)
    parser.add_argument("--runs-dir", default=conf.RUNS_DIR)
    parser.add_argument(
        "--response-pool", default=None, help="the response pool file, when it is not at its default place"
    )
    parser.add_argument(
        "--override", action="append", default=[], help="extra Hydra override for the repair run (repeatable)"
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    run_dir = Path(args.runs_dir) / "score" / args.judge / args.decoding
    path = run_dir / SCORE_FILE
    if not (run_dir / "summary.json").is_file() or not path.is_file():
        raise SystemExit(f"no finished scoring run in {run_dir}")
    cells = set(load_response_pool(Path(args.response_pool or conf.RESPONSE_POOL_FILE), needs=()))

    rows = read_rows(path)
    broken = [row for row in rows if not has_score(row)]
    repaired = [{"idx": idx, "completion_model": model} for idx, model in map(cell, broken)]
    print(f"{args.judge}: {len(rows)} rows, {len(broken)} without a score: {repaired}")
    if not broken or args.dry_run:
        print("nothing to do" if not broken else "dry run: nothing was changed")
        return

    stamp = new_stamp()
    before = back_up(run_dir, stamp, METADATA)
    raw_before = raw_calls(run_dir)
    keep_rows(path, has_score)
    print(f"backup in {before}; {len(broken)} rows removed")

    command = [
        sys.executable,
        "-m",
        "dllm_judges.runner.score",
        f"judge={args.judge}",
        f"decoding={args.decoding}",
        f"judge.unknown_retries={args.retries}",
        *args.override,
    ]
    if args.response_pool:
        command.append(f"paths.response_pool_file={args.response_pool}")
    print(" ".join(command), flush=True)
    result = subprocess.run(command, cwd=str(REPO_ROOT))
    summary = finalize(run_dir, stamp, args.retries, repaired, raw_before, cells)
    entry = summary["repairs"][-1]
    print(f"\nscore exited with code {result.returncode}")
    print(
        f"status {summary['status']} | rows {summary['rows']} | scored {summary['scored']} | raw calls added {entry['raw_calls_added']}"
    )
    print(f"still unreadable: {entry['still_unreadable'] or 'none'}")
    if summary["status"] != "completed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
