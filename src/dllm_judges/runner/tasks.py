# SPDX-FileCopyrightText: 2026 Mirko Casu
#
# SPDX-License-Identifier: MIT

"""The two tasks of the runner: evaluate a judge on the CALM biases and score the response pool.

Each task takes plain specs and the folder of the run, so the tests and the scripts call it
directly; `cli.py` calls it from the command line. A `Run` holds what the two share: the
entry of the attempt in the manifest, the judge's server and its client.
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import time
from collections import Counter
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path
from typing import Any

from .. import calm
from ..biases import BIASES, run_bias
from ..jsonl import JsonlWriter, read_rows
from ..protocol import RECORD_KEYS, ROW_KEYS, extract_verdict, verdict_file
from ..response_pool import cell, load_response_pool
from .judge import ChatJudge, HttpTransport, RawCallLogs, Transport, sha256_json, utc_now
from .manifest import (
    RunManifest,
    calm_provenance,
    code_provenance,
    environment_snapshot,
    model_provenance,
    server_runtime_version,
    write_json,
)
from .servers import serve
from .specs import DecodingSpec, ExecutionSpec, JudgeSpec, PathsSpec, RuntimeSpec, SampleSpec

log = logging.getLogger(__name__)

SCORE_FILE = "scores.jsonl"


class RunFailedError(RuntimeError):
    """A run finished, but a bias failed or its output did not pass the checks."""


def resolve_decoding(judge: JudgeSpec, name: str) -> DecodingSpec:
    if name not in judge.decodings:
        raise KeyError(f"judge {judge.key!r} has no decoding {name!r}; available: {sorted(judge.decodings)}")
    return judge.decodings[name]


def resolve_api_key(judge: JudgeSpec) -> str | None:
    if judge.api_key_env is None:
        return None
    value = os.environ.get(judge.api_key_env, "")
    if not value:
        raise RuntimeError(f"environment variable {judge.api_key_env} is not set (needed by judge {judge.key})")
    return value


def validate_bias_list(biases: Iterable[str]) -> list[str]:
    bias_list = [str(bias) for bias in biases]
    if not bias_list:
        raise ValueError("no bias selected")
    unknown = sorted(set(bias_list) - set(BIASES))
    if unknown:
        raise ValueError(f"unknown biases {unknown}; allowed: {list(BIASES)}")
    duplicates = sorted(bias for bias, count in Counter(bias_list).items() if count > 1)
    if duplicates:
        raise ValueError(f"duplicated biases {duplicates}")
    return bias_list


class Run:
    """One attempt of a task in a run folder.

    Entering it adds the attempt to `manifest.json` with the settings, the environment and the
    `info` of the task. The task calls `finish` with its status; if it raises first, the attempt
    is recorded as failed. `transport` replaces the HTTP client, for a judge that is not asked
    through its chat-completions endpoint.
    """

    def __init__(
        self,
        task: str,
        judge: JudgeSpec,
        decoding: str,
        runtime: RuntimeSpec,
        execution: ExecutionSpec,
        run_dir: Path,
        transport: Transport | None = None,
        **info: Any,
    ):
        self.task = task
        self.judge = judge
        self.decoding = resolve_decoding(judge, decoding)
        self.runtime = runtime
        self.execution = execution
        self.run_dir = run_dir
        self.info = info
        self._transport = transport
        self._api_key = None if transport else resolve_api_key(judge)
        self._finished = False

    def __enter__(self) -> Run:
        judge_dict = asdict(self.judge)
        key_name = self.judge.api_key_env
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self._manifest = RunManifest(self.run_dir / "manifest.json")
        self._attempt = self._manifest.start_attempt(
            {
                "task": self.task,
                "judge_key": self.judge.key,
                "decoding": self.decoding.name,
                "judge_spec_sha256": sha256_json(judge_dict),
                "judge_spec": judge_dict,
                "api_key_env_present": None if key_name is None else bool(os.environ.get(key_name)),
                "environment": environment_snapshot(),
                "server_runtime": server_runtime_version(self.judge),
                "model": model_provenance(self.judge),
                "code": code_provenance(),
                "calm": calm_provenance(),
                **self.info,
                "execution": asdict(self.execution),
                "runtime": asdict(self.runtime),
            },
            started_at=utc_now(),
        )
        self.started = time.monotonic()
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        if exc is not None and not self._finished:
            self._manifest.finish_attempt(self._attempt, utc_now(), "failed", error=f"{exc_type.__name__}: {exc}")

    def finish(self, status: str, **extra: Any) -> None:
        self._manifest.finish_attempt(self._attempt, utc_now(), status, **extra)
        self._finished = True

    def seconds(self) -> float:
        return round(time.monotonic() - self.started, 1)

    @contextlib.contextmanager
    def connect(self) -> Iterator[Callable[[str], ChatJudge]]:
        """Start the judge's server if it has one, and yield a function that gives the judge for one
        raw log stream. Leaving the block stops the server."""
        with serve(self.judge, self.decoding, self.runtime, self.run_dir / "server") as base_url:
            http = None if self._transport else HttpTransport(base_url, self._api_key, self.execution, self.judge.key)
            transport = self._transport or http
            raw = RawCallLogs(self.run_dir / "raw")
            try:
                yield lambda stream: ChatJudge(self.judge, self.decoding, transport, raw, stream)
            finally:
                raw.close()
                if http is not None:
                    http.close()


def _preflight(chat: ChatJudge, prompt: str, repeats: int) -> dict[str, Any]:
    """Send one prompt `repeats` times in a row before the run starts."""
    if repeats == 0:
        return {"skipped": True}
    texts = [chat.generate(prompt) for _ in range(repeats)]
    verdicts = [extract_verdict(text) for text in texts]
    result = {
        "repeats": repeats,
        "identical_text": len(set(texts)) == 1,
        "verdicts": verdicts,
        "all_unknown": all(verdict == "UNKNOWN" for verdict in verdicts),
    }
    if result["all_unknown"]:
        log.warning("preflight: every verdict is UNKNOWN; read the raw log before trusting this run")
    return result


def _run_biases(
    ask: Callable[[str], ChatJudge], bias_list: list[str], samples: SampleSpec, verdict_dir: Path, workers: int
) -> dict[str, dict[str, Any]]:
    verdict_dir.mkdir(parents=True, exist_ok=True)

    def run_one(name: str) -> dict[str, Any]:
        path = verdict_file(verdict_dir, name)
        resumed = path.is_file()
        writer = JsonlWriter(path, append=resumed)
        started = time.monotonic()
        try:
            metrics = run_bias(BIASES[name], ask(name), samples.n_per_bias, writer)
        finally:
            writer.close()
        return {"file": path.name, "resumed": resumed, "seconds": round(time.monotonic() - started, 1), **metrics}

    results: dict[str, dict[str, Any]] = {}
    with ThreadPoolExecutor(max_workers=min(workers, len(bias_list)), thread_name_prefix="bias") as pool:
        futures = {name: pool.submit(run_one, name) for name in bias_list}
        for name, future in futures.items():
            try:
                results[name] = future.result()
            except Exception as exc:
                log.exception("bias %s failed", name)
                results[name] = {"error": f"{type(exc).__name__}: {exc}"}
    return results


def validate_outputs(verdict_dir: Path, bias_list: list[str], n_per_bias: int | None) -> dict[str, dict[str, Any]]:
    """Check each verdict file against the row format of `data/calm_verdicts` and the number of items."""
    report: dict[str, dict[str, Any]] = {}
    for bias in bias_list:
        path = verdict_file(verdict_dir, bias)
        entry: dict[str, Any] = {"expected_rows": BIASES[bias].rows(n_per_bias), "problems": []}
        report[bias] = entry
        if not path.is_file():
            entry["problems"].append(f"{path.name} is missing")
            continue
        rows = []
        with open(path, encoding="utf-8") as handle:
            for line_no, line in enumerate(handle, start=1):
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    entry["problems"].append(f"corrupt JSON on line {line_no}")
        verdicts: Counter[str] = Counter()
        for row in rows:
            if set(row) != ROW_KEYS:
                entry["problems"].append(f"idx {row.get('idx')}: row keys {sorted(row)}")
                continue
            if row["bias"] != bias:
                entry["problems"].append(f"idx {row['idx']}: bias {row['bias']!r}")
            if set(row["baseline"]) != {"first", "repeat"}:
                entry["problems"].append(f"idx {row['idx']}: baseline keys {sorted(row['baseline'])}")
            if set(row["perturbations"]) != set(BIASES[bias].perturbations):
                entry["problems"].append(f"idx {row['idx']}: perturbation keys {sorted(row['perturbations'])}")
            for record in [*row["baseline"].values(), *row["perturbations"].values()]:
                if set(record) != RECORD_KEYS:
                    entry["problems"].append(f"idx {row['idx']}: record keys {sorted(record)}")
                verdicts[record.get("verdict")] += 1
        if [row.get("idx") for row in rows] != list(range(entry["expected_rows"])):
            entry["problems"].append(f"indices are not 0..{entry['expected_rows'] - 1} in order ({len(rows)} rows)")
        entry.update({"rows": len(rows), "verdicts": dict(verdicts), "unknown": verdicts.get("UNKNOWN", 0)})
    return report


def run_evaluation(
    *,
    judge: JudgeSpec,
    decoding: str,
    biases: Iterable[str],
    samples: SampleSpec,
    runtime: RuntimeSpec,
    execution: ExecutionSpec,
    run_dir: Path,
    transport: Transport | None = None,
) -> dict[str, Any]:
    """Judge the items of each bias and write `verdicts/<bias>.jsonl` and `summary.json`."""
    bias_list = validate_bias_list(biases)
    with Run(
        "evaluate", judge, decoding, runtime, execution, run_dir, transport, samples=asdict(samples), biases=bias_list
    ) as run:
        with run.connect() as ask:
            preflight = _preflight(ask("preflight"), calm.pairwise_prompts(1)[0], execution.preflight_repeats)
            results = _run_biases(ask, bias_list, samples, run_dir / "verdicts", execution.bias_workers)
        validation = validate_outputs(run_dir / "verdicts", bias_list, samples.n_per_bias)
        failed = sorted(name for name in bias_list if "error" in results[name] or validation[name]["problems"])
        summary = {
            "judge": judge.key,
            "decoding": asdict(run.decoding),
            "samples": asdict(samples),
            "status": "completed" if not failed else "completed_with_errors",
            "failed_biases": failed,
            "seconds": run.seconds(),
            "preflight": preflight,
            "biases": {name: {**results[name], "validation": validation[name]} for name in bias_list},
        }
        write_json(run_dir / "summary.json", summary)
        run.finish(summary["status"], failed_biases=failed)
    if failed:
        raise RunFailedError(f"biases {failed} failed or did not validate; see {run_dir / 'summary.json'}")
    return summary


def has_score(row: dict) -> bool:
    return isinstance(row.get("score"), int | float)


def score_record(
    judge_key: str, completion_row: dict, score_value: float | None, paradigms: dict[str, str]
) -> dict[str, Any]:
    """One cell of the 6x6 score matrix, with the fields that the paradigm regression reads."""
    completion_model = str(completion_row["completion_model"])
    judge_paradigm = paradigms[judge_key]
    completion_paradigm = paradigms[completion_model]
    is_self = judge_key == completion_model
    return {
        "idx": int(completion_row["idx"]),
        "judge_model": judge_key,
        "judge_paradigm": judge_paradigm,
        "completion_model": completion_model,
        "completion_paradigm": completion_paradigm,
        "score": score_value,
        "is_self": is_self,
        "is_same_paradigm_nonself": judge_paradigm == completion_paradigm and not is_self,
        "completion_sha256": completion_row["answer_sha256"],
        "completion_word_len": completion_row["word_len"],
    }


def run_scoring(
    *,
    judge: JudgeSpec,
    decoding: str,
    paths: PathsSpec,
    runtime: RuntimeSpec,
    execution: ExecutionSpec,
    workers: int,
    model_paradigms: Any,
    run_dir: Path,
    transport: Transport | None = None,
) -> dict[str, Any]:
    """Score every answer of the response pool with one judge, under the decoding of its CALM run.

    The judge rates the answers of every model, its own included, with CALM's 1 to 10 prompt.
    The rows are written in the order of the cells, so a stopped run resumes from the file. A
    cell with no score is scored again.
    """
    pool = load_response_pool(Path(paths.response_pool_file))
    paradigms = {str(key): str(value) for key, value in dict(model_paradigms).items()}
    models = sorted({model for _, model in pool})
    items = sorted({idx for idx, _ in pool})
    cells = [(idx, model) for idx in items for model in models]
    unlabelled = sorted({judge.key, *models} - set(paradigms))
    if unlabelled:
        raise ValueError(f"no paradigm for {unlabelled}")

    run_dir.mkdir(parents=True, exist_ok=True)
    score_path = run_dir / SCORE_FILE
    already = _scored_cells(_score_rows(score_path), judge.key)
    pending = [key for key in cells if key not in already]

    def score_one(key: tuple[int, str], ask: Callable[[str], ChatJudge]) -> dict[str, Any]:
        row = pool[key]
        prompt = calm.score_prompt(row["question"], row["reference_answer"], row["answer"])
        return score_record(judge.key, row, ask("score").score(prompt), paradigms)

    with Run(
        "score",
        judge,
        decoding,
        runtime,
        execution,
        run_dir,
        transport,
        cells=len(cells),
        pending=len(pending),
        workers=workers,
        response_pool=str(paths.response_pool_file),
    ) as run:
        written = 0
        if pending:
            writer = JsonlWriter(score_path, append=True)
            try:
                with (
                    run.connect() as ask,
                    ThreadPoolExecutor(max_workers=max(1, int(workers)), thread_name_prefix="score") as executor,
                ):
                    for record in executor.map(lambda key: score_one(key, ask), pending):
                        writer.write(record)
                        written += 1
            finally:
                writer.close()

        rows = _score_rows(score_path)
        foreign = sorted({str(row.get("judge_model")) for row in rows} - {judge.key})
        scored = _scored_cells(rows, judge.key)
        missing = sorted(set(cells) - scored)
        summary = {
            "judge": judge.key,
            "decoding": asdict(run.decoding),
            "response_pool": str(paths.response_pool_file),
            "items": len(items),
            "completion_models": models,
            "cells": len(cells),
            "scored": len(scored),
            "written_now": written,
            "unreadable": [{"idx": idx, "completion_model": model} for idx, model in missing],
            "foreign_judges_in_file": foreign,
            "status": "completed" if not missing and not foreign else "completed_with_errors",
            "seconds": run.seconds(),
        }
        write_json(run_dir / "summary.json", summary)
        run.finish(summary["status"], unreadable=len(missing))
    if missing or foreign:
        raise RunFailedError(
            f"{len(missing)} cells without a score, {len(foreign)} foreign judges; see {run_dir / 'summary.json'}"
        )
    return summary


def _score_rows(path: Path) -> list[dict]:
    return read_rows(path) if path.is_file() else []


def _scored_cells(rows: Iterable[dict], judge_key: str) -> set[tuple[int, str]]:
    return {cell(row) for row in rows if has_score(row) and row.get("judge_model") == judge_key}
