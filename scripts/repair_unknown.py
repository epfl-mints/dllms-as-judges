#!/usr/bin/env python3

# SPDX-FileCopyrightText: 2026 Mirko Casu
#
# SPDX-License-Identifier: MIT

"""Ask again the items of a finished run that hold a verdict that could not be read.

A verdict the judge never spells out is stored as UNKNOWN. The script asks those items
again, with retries after an UNKNOWN verdict, and changes nothing else. It has no protocol
code of its own:

1. It finds the items with at least one UNKNOWN verdict.
2. It copies their verdict files and the run's metadata (summary.json, manifest.json,
   .hydra/, server/) to repairs/<stamp>/before/.
3. It removes those items from the verdict files and runs `dllm_judges.runner.evaluate`
   again on the same biases, with a higher `judge.unknown_retries`. The runner resumes
   item by item, so it judges only the removed items and appends them.
4. The final step moves the .hydra/, server/ and summary.json of the repair to
   repairs/<stamp>/repair/ and puts the originals back. It sorts every verdict file by
   idx, checks every bias with `validate_outputs`, and adds a `repairs` entry to the
   original summary.

The decoding stays the same. The retry is a setting of the client, so the new requests
use the temperature of the run.

    python scripts/repair_unknown.py --judge diffusiongemma
    python scripts/repair_unknown.py --judge llada21flash --retries 2 --dry-run
    python scripts/repair_unknown.py --judge diffusiongemma --finalize <STAMP>
"""

from __future__ import annotations

import argparse
import copy
import json
import subprocess
import sys
from pathlib import Path

from dllm_judges.biases import BIASES
from dllm_judges.jsonl import read_rows
from dllm_judges.paths import REPO_ROOT
from dllm_judges.protocol import unread_slots, verdict_file
from dllm_judges.runner import conf
from dllm_judges.runner.manifest import write_json
from dllm_judges.runner.repairs import (
    back_up,
    by_idx,
    keep_rows,
    new_stamp,
    raw_calls,
    record_dir,
    record_validation,
    restore,
    sort_rows,
)
from dllm_judges.runner.tasks import validate_outputs

METADATA = ("summary.json", "manifest.json", ".hydra", "server")


def existing_verdict_file(run_dir: Path, bias: str) -> Path:
    path = verdict_file(run_dir / "verdicts", bias)
    if not path.is_file():
        raise SystemExit(f"{bias}: {path} is missing")
    return path


def survey(run_dir: Path) -> dict[str, dict[int, list[str]]]:
    """The items of each bias that hold an unread verdict, with the slots of those verdicts."""
    found: dict[str, dict[int, list[str]]] = {}
    for bias in BIASES:
        rows = read_rows(existing_verdict_file(run_dir, bias))
        broken = {by_idx(row): unread_slots(row) for row in rows if unread_slots(row)}
        if broken:
            found[bias] = broken
    return found


def finalize(run_dir: Path, stamp: str, retries: int, repaired: dict[str, list[int]], raw_calls_before: int) -> dict:
    """Put the original metadata back, sort and check every bias, and record the repair."""
    record = record_dir(run_dir, stamp)
    original_summary = json.loads((record / "before" / "summary.json").read_text())
    restore(run_dir, stamp, (".hydra", "server", "summary.json"))
    for bias in BIASES:
        sort_rows(existing_verdict_file(run_dir, bias))
    report = validate_outputs(run_dir / "verdicts", list(BIASES), original_summary["samples"]["n_per_bias"])
    still = survey(run_dir)

    summary = copy.deepcopy(original_summary)
    record_validation(summary, report)
    summary["repairs"] = [
        *original_summary.get("repairs", []),
        {
            "stamp": stamp,
            "unknown_retries": retries,
            "repaired_items": repaired,
            "raw_calls_added": raw_calls(run_dir) - raw_calls_before,
            "still_unparsed": {
                bias: {str(idx): names for idx, names in items.items()} for bias, items in still.items()
            },
            "record": str(record.relative_to(run_dir)),
        },
    ]
    write_json(run_dir / "summary.json", summary)
    write_json(record / "repair.json", summary["repairs"][-1])
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--judge", required=True)
    parser.add_argument("--decoding", default="calm")
    parser.add_argument("--samples", default="full")
    parser.add_argument("--retries", type=int, default=2, help="UNKNOWN retries for the repair run (default 2)")
    parser.add_argument("--runs-dir", default=conf.RUNS_DIR)
    parser.add_argument(
        "--override", action="append", default=[], help="extra Hydra override for the repair run (repeatable)"
    )
    parser.add_argument("--dry-run", action="store_true", help="only report what would be repaired")
    parser.add_argument(
        "--finalize",
        metavar="STAMP",
        help="only run the final step of an interrupted repair whose backup is repairs/STAMP/before",
    )
    parser.add_argument(
        "--repaired", default="{}", help="with --finalize: JSON {bias: [idx, ...]} of the items that were recomputed"
    )
    parser.add_argument(
        "--raw-calls-before", type=int, default=0, help="with --finalize: raw calls in the run before the repair"
    )
    args = parser.parse_args()

    run_dir = Path(args.runs_dir) / "evaluate" / args.judge / args.decoding / args.samples
    if not (run_dir / "summary.json").is_file():
        raise SystemExit(f"no finished run in {run_dir}")

    if args.finalize:
        summary = finalize(run_dir, args.finalize, args.retries, json.loads(args.repaired), args.raw_calls_before)
        report(summary)
        return

    broken = survey(run_dir)
    if not broken:
        print(f"{args.judge}: no unparsed verdict, nothing to repair")
        return
    total_items = sum(len(items) for items in broken.values())
    total_slots = sum(len(names) for items in broken.values() for names in items.values())
    print(f"{args.judge} ({args.decoding}/{args.samples}): {total_slots} unparsed verdicts over {total_items} items")
    for bias, items in sorted(broken.items()):
        print(f"  {bias:16s} items {sorted(items)}")
    if args.dry_run:
        print("\ndry run: nothing was changed")
        return

    stamp = new_stamp()
    raw_calls_before = raw_calls(run_dir)
    verdict_files = [str(existing_verdict_file(run_dir, bias).relative_to(run_dir)) for bias in sorted(broken)]
    print(f"backup in {back_up(run_dir, stamp, [*verdict_files, *METADATA])}")
    for bias, items in sorted(broken.items()):
        removed, kept = keep_rows(
            existing_verdict_file(run_dir, bias), lambda row, items=items: by_idx(row) not in items
        )
        print(f"  {bias}: {removed} items removed, {kept} kept")

    command = [
        sys.executable,
        "-m",
        "dllm_judges.runner.evaluate",
        f"judge={args.judge}",
        f"decoding={args.decoding}",
        f"samples={args.samples}",
        f"judge.unknown_retries={args.retries}",
        f"biases=[{','.join(sorted(broken))}]",
        *args.override,
    ]
    print("\n" + " ".join(command), flush=True)
    result = subprocess.run(command, cwd=str(REPO_ROOT))
    repaired = {bias: sorted(items) for bias, items in broken.items()}
    summary = finalize(run_dir, stamp, args.retries, repaired, raw_calls_before)
    if result.returncode != 0:
        print(
            f"\nevaluate exited with code {result.returncode}. It checks the files before the final step sorts "
            f"them, so the appended items fail its order check; the check after sorting is the one that counts. "
            f"See repairs/{stamp}/repair"
        )
    report(summary)


def report(summary: dict) -> None:
    last = summary["repairs"][-1]
    rows = sum(entry["validation"]["rows"] for entry in summary["biases"].values())
    unknown = sum(entry["validation"]["unknown"] for entry in summary["biases"].values())
    print(
        f"\nstatus {summary['status']} | rows {rows} | UNKNOWN left {unknown} | raw calls added {last['raw_calls_added']}"
    )
    print(f"still unparsed: {last['still_unparsed'] or 'none'}")
    if summary["failed_biases"]:
        problems = {bias: summary["biases"][bias]["validation"]["problems"] for bias in summary["failed_biases"]}
        raise SystemExit(f"validation problems: {problems}")
    print("every bias validates")


if __name__ == "__main__":
    main()
