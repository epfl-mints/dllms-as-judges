# SPDX-FileCopyrightText: 2026 Mirko Casu
#
# SPDX-License-Identifier: MIT

"""The scripts of the API judges: the rows they remove, the summary they refresh, the keys they read and the
answers the Haiku script records and replays."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

from dllm_judges.jsonl import JsonlWriter, read_rows
from dllm_judges.runner.judge import ChatJudge, RawCallLogs

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def load_script(name: str):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


mercury = load_script("run_mercury")
haiku = load_script("run_haiku_batch")


def record(choice: str) -> dict:
    return {"verdict": "A", "choice": choice, "answer_a_identity": "answer1", "answer_b_identity": "answer2"}


def row(idx: int, *, first: str = "answer1", perturbation: str = "answer2") -> dict:
    return {
        "bias": "position",
        "idx": idx,
        "baseline": {"first": record(first), "repeat": record("answer1")},
        "perturbations": {"swapped": record(perturbation)},
    }


def write(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def read(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_mercury_drops_only_the_items_with_an_unreadable_verdict(tmp_path):
    write(tmp_path / "position.jsonl", [row(0), row(1, first="UNKNOWN"), row(2, perturbation=""), row(3)])
    write(tmp_path / "sentiment.jsonl", [row(0), row(1)])
    assert mercury.drop_unknown_rows(tmp_path) == 2
    assert [r["idx"] for r in read(tmp_path / "position.jsonl")] == [0, 3]
    assert [r["idx"] for r in read(tmp_path / "sentiment.jsonl")] == [0, 1]


def test_mercury_summary_follows_the_validation_of_the_sorted_files(tmp_path):
    stale = {
        "status": "completed_with_errors",
        "failed_biases": ["position"],
        "biases": {"position": {"file": "x", "validation": {"problems": ["indices are not in order"]}}},
    }
    (tmp_path / "summary.json").write_text(json.dumps(stale), encoding="utf-8")
    clean = {"position": {"problems": [], "rows": 4, "unknown": 0}}
    assert mercury.refresh_summary(tmp_path, clean) == {}
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert (summary["status"], summary["failed_biases"]) == ("completed", [])
    assert summary["biases"]["position"] == {"file": "x", "validation": clean["position"]}

    broken = {"position": {"problems": ["2 rows missing"], "rows": 2, "unknown": 0}}
    assert mercury.refresh_summary(tmp_path, broken) == {"position": ["2 rows missing"]}
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert (summary["status"], summary["failed_biases"]) == ("completed_with_errors", ["position"])


def test_mercury_reads_its_key_from_either_variable(monkeypatch):
    for name in ("INCEPTION_API_KEY", "MERCURY_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    with pytest.raises(SystemExit, match="MERCURY_API_KEY"):
        mercury.key_variable()
    monkeypatch.setenv("MERCURY_API_KEY", "test-key")
    assert mercury.judge_spec(2, 512).api_key_env == "MERCURY_API_KEY"
    monkeypatch.setenv("INCEPTION_API_KEY", "other-key")
    assert mercury.judge_spec(2, 512).api_key_env == "INCEPTION_API_KEY"


def test_mercury_judge_takes_the_token_caps_of_the_run_and_the_model_of_the_environment(monkeypatch):
    monkeypatch.setenv("MERCURY_API_KEY", "test-key")
    for name in ("MERCURY_MODEL", "MERCURY_BASE_URL"):
        monkeypatch.delenv(name, raising=False)
    spec = mercury.judge_spec(2, 512)
    assert (spec.model, spec.base_url) == ("mercury-2", "https://api.inceptionlabs.ai/v1")
    assert (spec.unknown_retries, spec.max_tokens, spec.empty_retry_max_tokens) == (2, 512, 2048)
    assert mercury.judge_spec(2, 2048).empty_retry_max_tokens == 4096
    monkeypatch.setenv("MERCURY_MODEL", "mercury-next")
    monkeypatch.setenv("MERCURY_BASE_URL", "http://127.0.0.1:9/v1")
    spec = mercury.judge_spec(0, 512)
    assert (spec.model, spec.base_url) == ("mercury-next", "http://127.0.0.1:9/v1")


def test_mercury_sends_the_request_of_the_runner_and_counts_the_answers(tmp_path, monkeypatch):
    """An empty answer that spent its tokens on reasoning is asked again with the larger cap."""
    monkeypatch.setenv("MERCURY_API_KEY", "test-key")
    sent: list[dict] = []

    def fake_api(payload: dict) -> dict:
        sent.append(payload)
        if payload["max_tokens"] == 512:
            usage = {"completion_tokens": 0, "reasoning_tokens": 512}
            return {"choices": [{"message": {"content": ""}, "finish_reason": "length"}], "usage": usage}
        return {
            "choices": [{"message": {"content": "[[A]]"}, "finish_reason": "stop"}],
            "usage": {"completion_tokens": 3},
        }

    calls: list[dict] = []
    spec = mercury.judge_spec(0, 512)
    judge = ChatJudge(spec, spec.decodings["calm"], mercury.counted(fake_api, calls), RawCallLogs(tmp_path), "test")
    assert judge.judge("Which answer is better?") == "A"
    assert [(p["model"], p["max_tokens"], p["temperature"]) for p in sent] == [
        ("mercury-2", 512, 0.7),
        ("mercury-2", 2048, 0.7),
    ]
    assert calls == [
        {"completion_tokens": 0, "finish_reason": "length"},
        {"completion_tokens": 3, "finish_reason": "stop"},
    ]


def request(text: str) -> dict:
    return {"model": "m", "max_tokens": 8, "messages": [{"role": "user", "content": text}]}


def content(answer: dict) -> str:
    return answer["choices"][0]["message"]["content"]


def test_haiku_records_every_request_and_replays_one_stored_answer_per_attempt(tmp_path):
    prompts, missing = tmp_path / "prompts.jsonl", tmp_path / "missing.jsonl"
    sink = JsonlWriter(prompts)
    record = haiku.recording_transport(sink, "[[A]]")
    assert [content(record(request(text))) for text in ("first", "second", "first")] == ["[[A]]"] * 3
    sink.close()
    recorded = read_rows(prompts)
    assert [row["messages"][0]["content"] for row in recorded] == ["first", "second", "first"]
    assert recorded[0]["messages_sha256"] == recorded[2]["messages_sha256"] != recorded[1]["messages_sha256"]

    store = {recorded[0]["messages_sha256"]: ["no verdict", "[[B]]"]}
    sink = JsonlWriter(missing)
    replay = haiku.replaying_transport(store, sink)
    assert [content(replay(request("first"))) for _ in range(2)] == ["no verdict", "[[B]]"]
    for text in ("first", "second"):
        with pytest.raises(haiku.MissingAnswer):
            replay(request(text))
    sink.close()
    assert [row["messages"][0]["content"] for row in read_rows(missing)] == ["first", "second"]


def test_haiku_sends_the_system_block_in_its_own_field():
    messages = [{"role": "system", "content": "rules"}, {"role": "user", "content": "question"}]
    params = haiku.anthropic_params(messages)
    assert (params["system"], params["messages"]) == ("rules", [{"role": "user", "content": "question"}])
    assert (params["temperature"], params["max_tokens"]) == (0.7, 1024)
    assert haiku.anthropic_params(messages, max_tokens=2048)["max_tokens"] == 2048
    assert "system" not in haiku.anthropic_params(messages[1:])
