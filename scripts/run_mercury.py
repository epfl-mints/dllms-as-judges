#!/usr/bin/env python3

# SPDX-FileCopyrightText: 2026 Mirko Casu
#
# SPDX-License-Identifier: MIT

"""Run Mercury-2 through the Inception API, on the nine CALM biases and on the 900 pointwise scores.

The runner builds each request and its HTTP client sends it: an OpenAI-compatible
/v1/chat/completions call with model mercury-2, temperature 0.7 and a token cap. An unreadable
verdict is asked again (`--retries`, default 2). A run resumes, so items already written are not
sent again.

  run     the nine CALM biases. With --drop-unknown, the items that still hold an unreadable
          verdict are removed first and judged again. Raise --max-tokens if they stay unreadable.
  score   the 900 pointwise 1 to 10 scores of the response pool.

The key is read from INCEPTION_API_KEY or MERCURY_API_KEY and is never written to disk.
MERCURY_MODEL and MERCURY_BASE_URL replace the model and the base URL of `conf.py`
(https://api.inceptionlabs.ai/v1), and the manifest of the run records them. Files go to
<work>/runs/mercury/; `dllm_judges/runner/conf.py` sets the work folder.

    python scripts/run_mercury.py run --retries 2 --max-tokens 512
    python scripts/run_mercury.py run --drop-unknown --max-tokens 2048
    python scripts/run_mercury.py score --max-tokens 1024
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from dllm_judges.biases import BIASES
from dllm_judges.protocol import unread_slots
from dllm_judges.runner import conf
from dllm_judges.runner.direct import configured_judge, http_transport, run_task
from dllm_judges.runner.judge import Transport
from dllm_judges.runner.manifest import write_json
from dllm_judges.runner.repairs import keep_rows, record_validation, sort_rows
from dllm_judges.runner.specs import JudgeSpec
from dllm_judges.runner.tasks import RunFailedError, validate_outputs

STORE = Path(conf.RUNS_DIR) / "mercury"
KEY_VARIABLES = ("INCEPTION_API_KEY", "MERCURY_API_KEY")


def key_variable() -> str:
    """The first of the two variables that holds a key."""
    for name in KEY_VARIABLES:
        if os.getenv(name):
            return name
    raise SystemExit("no Inception key: set MERCURY_API_KEY or INCEPTION_API_KEY")


def drop_unknown_rows(verdict_dir: Path) -> int:
    """Remove the items that hold an unreadable verdict, so that the runner judges them again."""
    return sum(keep_rows(path, lambda row: not unread_slots(row))[0] for path in sorted(verdict_dir.glob("*.jsonl")))


def refresh_summary(run_dir: Path, report: dict) -> dict:
    """Write the checks of the sorted files into summary.json and return the problems left, by bias."""
    problems = {bias: entry["problems"] for bias, entry in report.items() if entry["problems"]}
    path = run_dir / "summary.json"
    if path.is_file():
        summary = json.loads(path.read_text(encoding="utf-8"))
        record_validation(summary, report)
        write_json(path, summary)
    return problems


def counted(transport: Transport, calls: list) -> Transport:
    """`transport`, which also adds the output length and the finish reason of each answer to `calls`."""

    def post(payload: dict) -> dict:
        answer = transport(payload)
        calls.append(
            {
                "completion_tokens": (answer.get("usage") or {}).get("completion_tokens"),
                "finish_reason": (answer.get("choices") or [{}])[0].get("finish_reason"),
            }
        )
        return answer

    return post


def judge_spec(retries: int, max_tokens: int) -> JudgeSpec:
    """The Mercury-2 judge of `conf.py` with the retries and the token cap of this run, the variable that
    holds the key, and the model and base URL of the environment if it sets them. An empty answer that
    spent its tokens on reasoning is asked again with a larger cap, so that cap stays above the new
    `max_tokens`."""
    base = configured_judge("mercury2")
    empty_retry = None if base.empty_retry_max_tokens is None else max(base.empty_retry_max_tokens, 2 * max_tokens)
    return configured_judge(
        "mercury2",
        model=os.getenv("MERCURY_MODEL") or base.model,
        base_url=os.getenv("MERCURY_BASE_URL") or base.base_url,
        api_key_env=key_variable(),
        unknown_retries=retries,
        max_tokens=max_tokens,
        empty_retry_max_tokens=empty_retry,
    )


def report_calls(calls: list) -> None:
    if calls:
        lengths = [c["completion_tokens"] or 0 for c in calls]
        capped = sum(1 for c in calls if c["finish_reason"] == "length")
        print(f"{len(calls)} calls, mean output {sum(lengths) / len(lengths):.0f} tokens, {capped} hit the cap")


def run(args) -> None:
    run_dir = STORE / "runs" / "evaluate"
    if args.drop_unknown:
        print(
            f"{drop_unknown_rows(run_dir / 'verdicts')} items with an unreadable verdict dropped; they are computed again with max_tokens {args.max_tokens}"
        )
    calls: list = []
    judge = judge_spec(args.retries, args.max_tokens)
    try:
        summary = run_task("evaluate", judge, counted(http_transport(judge), calls), run_dir)
        print("status", summary["status"])
    except RunFailedError as exc:
        if not args.drop_unknown:
            raise
        print(f"check before the items judged again are sorted (they fail the order check until then): {exc}")
    finally:
        report_calls(calls)
    if args.drop_unknown:
        for path in sorted((run_dir / "verdicts").glob("*.jsonl")):
            sort_rows(path)
        report = validate_outputs(run_dir / "verdicts", list(BIASES), None)
        problems = refresh_summary(run_dir, report)
        unknown = sum(entry.get("unknown", 0) for entry in report.values())
        print(f"after sorting: {unknown} unreadable verdicts left, problems: {problems or 'none'}")


def score(args) -> None:
    calls: list = []
    judge = judge_spec(args.retries, args.max_tokens)
    try:
        summary = run_task(
            "score", judge, counted(http_transport(judge), calls), STORE / "runs" / "score", args.workers
        )
        print("status", summary["status"])
    finally:
        report_calls(calls)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run")
    r.add_argument("--retries", type=int, default=2)
    r.add_argument("--max-tokens", type=int, default=512)
    r.add_argument(
        "--drop-unknown", action="store_true", help="first drop the items that still hold an unreadable verdict"
    )
    r.set_defaults(func=run)
    sc = sub.add_parser("score")
    sc.add_argument("--retries", type=int, default=2)
    sc.add_argument("--max-tokens", type=int, default=1024)
    sc.add_argument("--workers", type=int, default=conf.SCORE_WORKERS)
    sc.set_defaults(func=score)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
