#!/usr/bin/env python3

# SPDX-FileCopyrightText: 2026 Mirko Casu
#
# SPDX-License-Identifier: MIT

"""Run Claude-Haiku-4.5 through the Anthropic Message Batches API, with the prompts of the runner.

The runner builds every prompt, so this script runs it twice:

  record   run evaluate or score with a judge that always gives the same answer, and write every
           request it would have sent to a file. No API call is made. The prompts depend only on
           the CALM data, so the second pass builds the same ones.
  submit   send the recorded prompts to the Message Batches API and store the batch ids.
  collect  wait for the batches and store the answers, keyed by the hash of the messages.
  replay   run the runner again with a judge that gives the stored answers instead of calling the
           API. This writes the usual verdicts/, scores.jsonl, raw/ and summary.json of a run. A
           request with no stored answer, such as a retry after an UNKNOWN verdict, goes to
           <task>_missing.jsonl. Send those with `submit --only-missing`, collect, and replay again.
  smoke    send a few recorded prompts as ordinary messages, to check the format and the answer
           length before paying for the full run.

Each request holds the system block and the user message of the runner (Anthropic takes the
system block as a separate field), temperature 0.7 and max_tokens 1024. With 512 tokens the
answer was often cut before the verdict. An unreadable answer is asked again up to two times.

The key is read from ANTHROPIC_API_KEY and is never written to disk. Files go to
<work>/runs/haiku_batch/; `dllm_judges/runner/conf.py` sets the work folder.

    python scripts/run_haiku_batch.py record --task evaluate
    python scripts/run_haiku_batch.py smoke --n 20
    python scripts/run_haiku_batch.py submit --task evaluate --yes
    python scripts/run_haiku_batch.py collect --task evaluate
    python scripts/run_haiku_batch.py replay --task evaluate
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

from dllm_judges.jsonl import JsonlWriter, read_rows
from dllm_judges.runner import conf
from dllm_judges.runner.direct import configured_judge, run_task
from dllm_judges.runner.judge import Transport
from dllm_judges.runner.tasks import RunFailedError

MODEL = "claude-haiku-4-5-20251001"
TEMPERATURE = conf.CALM_TEMPERATURE
MAX_TOKENS = 1024
UNKNOWN_RETRIES = 2
STORE = Path(conf.RUNS_DIR) / "haiku_batch"
CANNED_ANSWERS = {"evaluate": "[[A]]", "score": "Rating: [[5]]"}


def api_key() -> str:
    key = os.getenv("ANTHROPIC_API_KEY")
    if not key:
        raise SystemExit("no Anthropic key: set ANTHROPIC_API_KEY")
    return key


def sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def anthropic_params(messages: list[dict[str, str]], max_tokens: int | None = None) -> dict:
    """The chat messages of the runner as an Anthropic request, with the system block in its own field."""
    system = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
    turns = [{"role": m["role"], "content": m["content"]} for m in messages if m["role"] != "system"]
    params = {"model": MODEL, "max_tokens": max_tokens or MAX_TOKENS, "temperature": TEMPERATURE, "messages": turns}
    if system:
        params["system"] = system
    return params


class MissingAnswer(RuntimeError):
    """The replay store has no answer left for this request."""


def request_row(payload: dict) -> dict:
    """The messages of a request and their hash, which is the key of the stored answers."""
    messages = payload["messages"]
    return {"messages_sha256": sha(json.dumps(messages, sort_keys=True, ensure_ascii=False)), "messages": messages}


def answer(content: str) -> dict:
    return {"model": MODEL, "choices": [{"message": {"content": content}, "finish_reason": "stop"}], "usage": {}}


def recording_transport(sink: JsonlWriter, canned: str) -> Transport:
    """Write each request to `sink` and always give the answer `canned`."""

    def post(payload: dict) -> dict:
        sink.write(request_row(payload))
        return answer(canned)

    return post


def replaying_transport(store: dict[str, list[str]], sink: JsonlWriter) -> Transport:
    """Give the stored answers of each request, one per attempt. A request with no answer left is
    written to `sink`."""

    def post(payload: dict) -> dict:
        row = request_row(payload)
        answers = store.get(row["messages_sha256"]) or []
        if not answers:
            sink.write(row)
            raise MissingAnswer(f"no stored answer for request {row['messages_sha256']}")
        return answer(answers.pop(0))

    return post


def run_with(transport: Transport, task: str, run_dir: Path) -> dict:
    """Run the task with the retries and the token cap of the batch requests."""
    judge = configured_judge("claudehaiku45", unknown_retries=UNKNOWN_RETRIES, max_tokens=MAX_TOKENS)
    return run_task(task, judge, transport, run_dir)


def record(args) -> None:
    STORE.mkdir(parents=True, exist_ok=True)
    out = STORE / f"{args.task}_prompts.jsonl"
    run_dir = Path(args.run_dir) if args.run_dir else STORE / "record" / args.task
    if args.run_dir is None and run_dir.exists():
        raise SystemExit(f"{run_dir} exists; remove it to record again")
    sink = JsonlWriter(out)
    try:
        summary = run_with(recording_transport(sink, CANNED_ANSWERS[args.task]), args.task, run_dir)
    finally:
        sink.close()
    rows = read_rows(out)
    unique = {row["messages_sha256"] for row in rows}
    print(f"recorded {len(rows)} requests ({len(unique)} distinct) -> {out}; run status {summary['status']}")


def submit(args) -> None:
    """Send the recorded prompts. The custom_id holds the round number, so that the same prompt sent
    in a later round gets a new id: the replay needs one stored answer per attempt."""
    import anthropic

    rows = read_rows(STORE / f"{args.task}_prompts.jsonl")
    if args.only_missing:
        rows = read_rows(STORE / f"{args.task}_missing.jsonl")
    history = STORE / f"{args.task}_batches.json"
    round_index = len(json.loads(history.read_text())) + 1 if history.is_file() else 1
    seen: dict[str, int] = {}
    requests = []
    for row in rows:
        key = row["messages_sha256"]
        seen[key] = seen.get(key, 0) + 1
        requests.append(
            {
                "custom_id": f"{key[:40]}-r{round_index}-{seen[key]}",
                "params": anthropic_params(row["messages"], args.max_tokens),
                "key": key,
            }
        )
    if args.limit:
        requests = requests[: args.limit]
    chars = sum(len(json.dumps(r["params"]["messages"])) for r in requests)
    print(f"{len(requests)} requests, about {chars / 3.6 / 1e6:.2f}M input tokens")
    if not args.yes:
        raise SystemExit("add --yes to send this batch")
    client = anthropic.Anthropic(api_key=api_key())
    index = {r["custom_id"]: r["key"] for r in requests}
    ids_file = STORE / f"{args.task}_custom_ids.json"
    known = json.loads(ids_file.read_text()) if ids_file.is_file() else {}
    ids_file.write_text(json.dumps({**known, **index}, indent=2))
    batches = json.loads(history.read_text()) if history.is_file() else []
    for start in range(0, len(requests), args.chunk):
        chunk = [{"custom_id": r["custom_id"], "params": r["params"]} for r in requests[start : start + args.chunk]]
        batch = client.messages.batches.create(requests=chunk)
        batches.append(batch.id)
        history.write_text(json.dumps(batches, indent=2))
        print(f"batch {batch.id}: {len(chunk)} requests, status {batch.processing_status}", flush=True)


def collect(args) -> None:
    import anthropic

    client = anthropic.Anthropic(api_key=api_key())
    batches = json.loads((STORE / f"{args.task}_batches.json").read_text())
    index = json.loads((STORE / f"{args.task}_custom_ids.json").read_text())
    out = STORE / f"{args.task}_answers.jsonl"
    done = (
        set() if args.allow_duplicates else ({row["custom_id"] for row in read_rows(out)} if out.is_file() else set())
    )
    with out.open("a", encoding="utf-8") as handle:
        for batch_id in batches:
            while True:
                batch = client.messages.batches.retrieve(batch_id)
                if batch.processing_status == "ended":
                    break
                print(f"{batch_id}: {batch.processing_status} {batch.request_counts}", flush=True)
                time.sleep(args.poll_s)
            counts = {"succeeded": 0, "errored": 0, "other": 0}
            for entry in client.messages.batches.results(batch_id):
                if entry.custom_id in done:
                    continue
                if entry.result.type == "succeeded":
                    message = entry.result.message
                    text = "".join(block.text for block in message.content if block.type == "text")
                    handle.write(
                        json.dumps(
                            {
                                "custom_id": entry.custom_id,
                                "messages_sha256": index[entry.custom_id],
                                "content": text,
                                "stop_reason": message.stop_reason,
                                "usage": {
                                    "input_tokens": message.usage.input_tokens,
                                    "output_tokens": message.usage.output_tokens,
                                },
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
                    counts["succeeded"] += 1
                else:
                    counts["errored" if entry.result.type == "errored" else "other"] += 1
                    print(f"  {entry.custom_id}: {entry.result.type}", flush=True)
            print(f"{batch_id}: {counts}", flush=True)
    rows = read_rows(out)
    tokens_in = sum(r["usage"]["input_tokens"] for r in rows)
    tokens_out = sum(r["usage"]["output_tokens"] for r in rows)
    print(f"{len(rows)} answers stored; {tokens_in / 1e6:.2f}M input, {tokens_out / 1e6:.2f}M output tokens")


def replay(args) -> None:
    store: dict[str, list[str]] = {}
    for row in read_rows(STORE / f"{args.task}_answers.jsonl"):
        store.setdefault(row["messages_sha256"], []).append(row["content"])
    run_dir = Path(args.run_dir) if args.run_dir else STORE / "runs" / args.task
    missing = STORE / f"{args.task}_missing.jsonl"
    sink = JsonlWriter(missing)
    try:
        summary = run_with(replaying_transport(store, sink), args.task, run_dir)
        print(f"replay status {summary['status']} -> {run_dir}")
    except (MissingAnswer, RunFailedError) as exc:
        if not read_rows(missing):
            raise
        print(f"replay stopped: {exc}")
    finally:
        sink.close()
    rows = read_rows(missing)
    if rows:
        print(f"{len(rows)} requests without an answer in {missing}; submit them with --only-missing")


def smoke(args) -> None:
    import anthropic

    recorded = read_rows(STORE / f"{args.task}_prompts.jsonl")[: args.n]
    client = anthropic.Anthropic(api_key=api_key())
    out = STORE / f"smoke_{args.task}.jsonl"
    input_tokens = output_tokens = 0
    with out.open("w", encoding="utf-8") as handle:
        for i, row in enumerate(recorded, 1):
            started = time.monotonic()
            message = client.messages.create(**anthropic_params(row["messages"]))
            text = "".join(block.text for block in message.content if block.type == "text")
            input_tokens += message.usage.input_tokens
            output_tokens += message.usage.output_tokens
            handle.write(
                json.dumps(
                    {
                        "messages_sha256": row["messages_sha256"],
                        "content": text,
                        "stop_reason": message.stop_reason,
                        "usage": {
                            "input_tokens": message.usage.input_tokens,
                            "output_tokens": message.usage.output_tokens,
                        },
                        "latency_s": round(time.monotonic() - started, 2),
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            print(
                f"{i}/{len(recorded)} in {message.usage.input_tokens} out {message.usage.output_tokens} "
                f"stop {message.stop_reason} | {text[:80]!r}",
                flush=True,
            )
    print(f"\nmean input {input_tokens / len(recorded):.0f}, mean output {output_tokens / len(recorded):.0f} tokens")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    for name, func in (
        ("record", record),
        ("submit", submit),
        ("collect", collect),
        ("replay", replay),
        ("smoke", smoke),
    ):
        p = sub.add_parser(name)
        p.add_argument("--task", default="evaluate", choices=["evaluate", "score"])
        p.set_defaults(func=func)
        if name == "smoke":
            p.add_argument("--n", type=int, default=20)
        if name == "submit":
            p.add_argument("--yes", action="store_true", help="actually send the batch")
            p.add_argument("--limit", type=int, default=None)
            p.add_argument("--chunk", type=int, default=20000)
            p.add_argument("--only-missing", action="store_true")
            p.add_argument(
                "--max-tokens",
                type=int,
                default=None,
                help="raise the cap for this batch (an answer cut at the cap holds no verdict)",
            )
        if name == "collect":
            p.add_argument("--poll-s", type=int, default=60)
            p.add_argument(
                "--allow-duplicates", action="store_true", help="store answers whose custom_id was already collected"
            )
        if name in ("replay", "record"):
            p.add_argument("--run-dir", default=None)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
