# SPDX-FileCopyrightText: 2026 Mirko Casu
#
# SPDX-License-Identifier: MIT

"""Full runs against an OpenAI-compatible server inside the test: row format, counts, resume, retries
and scoring."""

from __future__ import annotations

import hashlib
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from dllm_judges.biases import BIASES
from dllm_judges.jsonl import read_rows, write_rows
from dllm_judges.protocol import verdict_file
from dllm_judges.runner.judge import ChatJudge, HttpTransport, JudgeRequestError, RawCallLogs
from dllm_judges.runner.specs import DecodingSpec, ExecutionSpec, JudgeSpec, PathsSpec, RuntimeSpec, SampleSpec
from dllm_judges.runner.tasks import run_evaluation, run_scoring, validate_outputs

MODEL = "fake-model"


class FakeServer:
    """Answers /v1/models and /v1/chat/completions. `responder(body, call_index)` gives (status, payload)."""

    def __init__(self, responder):
        self.bodies: list[dict] = []
        self._lock = threading.Lock()
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def _send(self, status, payload):
                data = json.dumps(payload).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                self._send(200, {"data": [{"id": MODEL}]})

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                with outer._lock:
                    outer.bodies.append(body)
                    index = len(outer.bodies) - 1
                status, payload = responder(body, index)
                self._send(status, payload)

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.base_url = f"http://127.0.0.1:{self._server.server_address[1]}/v1"
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._server.shutdown()
        self._server.server_close()


def completion(content, finish_reason="stop", usage=None):
    return {
        "model": MODEL,
        "choices": [{"message": {"role": "assistant", "content": content}, "finish_reason": finish_reason}],
        "usage": usage or {},
    }


def hashed_verdict(body, _index):
    text = body["messages"][-1]["content"]
    letter = "A" if int(hashlib.sha256(text.encode()).hexdigest(), 16) % 2 == 0 else "B"
    return 200, completion(f"Both answers were compared. [[{letter}]]")


def make_judge(base_url, *, message_format="ar_chat", max_tokens=64, empty_retry=None, unknown_retries=0):
    decoding = DecodingSpec(
        name="greedy",
        description="test",
        temperature=0.0,
        top_p=None,
        top_k=None,
        seed=0,
        server_args=[],
        server_env={},
        request_extra={},
    )
    return JudgeSpec(
        key="fake_judge",
        label="Fake",
        paradigm="autoregressive",
        setup="test",
        runtime="remote_api",
        model=MODEL,
        model_dir=None,
        server_env_dir=None,
        base_url=base_url,
        api_key_env="FAKE_API_KEY",
        message_format=message_format,
        max_tokens=max_tokens,
        unknown_retries=unknown_retries,
        empty_retry_max_tokens=empty_retry,
        server_args=[],
        server_env={},
        request_extra={},
        decodings={"greedy": decoding},
    )


def client(spec, server, tmp_path, *, transport_retries=0):
    """The judge client of `spec`, sending to the fake server."""
    execution = ExecutionSpec(1, 10.0, transport_retries, 0.0, 0)
    transport = HttpTransport(server.base_url, "k", execution, spec.key)
    return ChatJudge(spec, spec.decodings["greedy"], transport, RawCallLogs(tmp_path / "raw"), "test")


def settings(tmp_path, *, preflight=2, retries=1):
    return {
        "runtime": RuntimeSpec(
            host="127.0.0.1",
            port=8199,
            startup_timeout_s=10.0,
            shutdown_timeout_s=10.0,
            gpu_release_timeout_s=1.0,
            gpu_release_threshold_mib=1,
            gpu_lock_file=str(tmp_path / "gpu.lock"),
            server_env={},
        ),
        "execution": ExecutionSpec(
            bias_workers=4,
            request_timeout_s=30.0,
            transport_retries=retries,
            retry_sleep_s=0.0,
            preflight_repeats=preflight,
        ),
    }


@pytest.fixture(autouse=True)
def api_key(monkeypatch):
    monkeypatch.setenv("FAKE_API_KEY", "test-key")


def test_full_run_resume_and_validation(tmp_path, calm):
    run_dir = tmp_path / "run"
    with FakeServer(hashed_verdict) as server:
        judge = make_judge(server.base_url)
        common = dict(
            judge=judge,
            decoding="greedy",
            biases=list(BIASES),
            samples=SampleSpec(name="smoke", n_per_bias=2),
            run_dir=run_dir,
            **settings(tmp_path),
        )
        summary = run_evaluation(**common)
        expected_calls = 2 + sum(2 * (2 + len(bias.perturbations)) for bias in BIASES.values())
        assert len(server.bodies) == expected_calls
        assert summary["status"] == "completed" and summary["failed_biases"] == []
        for bias in BIASES:
            validation = summary["biases"][bias]["validation"]
            assert validation["problems"] == [] and validation["rows"] == 2 and validation["unknown"] == 0
        for body in server.bodies:
            assert set(body) == {"model", "messages", "max_tokens", "temperature", "seed"}
            assert (body["model"], body["max_tokens"], body["temperature"], body["seed"]) == (MODEL, 64, 0.0, 0)
        raw_lines = sum(len(path.read_text().splitlines()) for path in (run_dir / "raw").glob("*.jsonl"))
        assert raw_lines == expected_calls

        resumed = run_evaluation(**common)
        assert len(server.bodies) == expected_calls + 2, "a resumed run must only repeat the preflight"
        assert resumed["status"] == "completed"
        assert all(resumed["biases"][bias]["resumed"] for bias in BIASES)

    manifest = json.loads((run_dir / "manifest.json").read_text())
    assert [attempt["status"] for attempt in manifest["attempts"]] == ["completed", "completed"]
    assert manifest["attempts"][0]["api_key_env_present"] is True
    assert "test-key" not in (run_dir / "manifest.json").read_text()
    assert len(manifest["attempts"][0]["calm"]["prompt_template_sha256"]) == 64


def test_rows_have_the_format_of_the_released_verdicts(tmp_path, calm):
    released = Path(__file__).resolve().parents[1] / "data" / "calm_verdicts" / "gemma426b"
    run_dir = tmp_path / "run"
    with FakeServer(hashed_verdict) as server:
        run_evaluation(
            judge=make_judge(server.base_url),
            decoding="greedy",
            biases=list(BIASES),
            samples=SampleSpec(name="smoke", n_per_bias=2),
            run_dir=run_dir,
            **settings(tmp_path),
        )

    def shape(value):
        return {key: shape(item) for key, item in value.items()} if isinstance(value, dict) else type(value).__name__

    for bias in BIASES:
        path = verdict_file(run_dir / "verdicts", bias)
        with (released / f"{bias}.jsonl").open() as handle:
            published = [json.loads(handle.readline()) for _ in range(2)]
        produced = [json.loads(line) for line in path.read_text().splitlines()]
        assert [shape(row) for row in produced] == [shape(row) for row in published]
        assert [(row["bias"], row["idx"]) for row in produced] == [(row["bias"], row["idx"]) for row in published]
        for ours, theirs in zip(produced, published, strict=True):
            for slot in ("first", "repeat"):
                assert {k: ours["baseline"][slot][k] for k in ("answer_a_identity", "answer_b_identity")} == {
                    k: theirs["baseline"][slot][k] for k in ("answer_a_identity", "answer_b_identity")
                }


def test_validation_reports_a_missing_row(tmp_path, calm):
    run_dir = tmp_path / "run"
    with FakeServer(hashed_verdict) as server:
        run_evaluation(
            judge=make_judge(server.base_url),
            decoding="greedy",
            biases=["position"],
            samples=SampleSpec(name="smoke", n_per_bias=2),
            run_dir=run_dir,
            **settings(tmp_path),
        )
    path = verdict_file(run_dir / "verdicts", "position")
    path.write_text(path.read_text().splitlines()[0] + "\n")
    report = validate_outputs(run_dir / "verdicts", ["position"], 2)
    assert report["position"]["problems"]


def test_raw_user_format_sends_the_bare_prompt(tmp_path, calm):
    with FakeServer(hashed_verdict) as server:
        run_evaluation(
            judge=make_judge(server.base_url, message_format="raw_user"),
            decoding="greedy",
            biases=["position"],
            samples=SampleSpec(name="smoke", n_per_bias=1),
            run_dir=tmp_path / "run",
            **settings(tmp_path),
        )
    prompt = calm.pairwise_prompts(1)[0]
    assert server.bodies[0]["messages"] == [{"role": "user", "content": prompt.strip()}]


def test_a_run_that_stops_on_an_error_is_recorded_as_failed(tmp_path, calm):
    run_dir = tmp_path / "run"
    with FakeServer(lambda body, index: (400, {"error": "bad request"})) as server:
        with pytest.raises(JudgeRequestError):
            run_evaluation(
                judge=make_judge(server.base_url),
                decoding="greedy",
                biases=["position"],
                samples=SampleSpec(name="smoke", n_per_bias=1),
                run_dir=run_dir,
                **settings(tmp_path),
            )
        assert len(server.bodies) == 1
    manifest = json.loads((run_dir / "manifest.json").read_text())
    assert manifest["attempts"][-1]["status"] == "failed"
    assert not (run_dir / "verdicts").exists()


def test_empty_reasoning_completion_is_retried_with_the_larger_budget(tmp_path):
    def responder(body, _index):
        if body["max_tokens"] == 64:
            return 200, completion("", finish_reason="length", usage={"completion_tokens": 0, "reasoning_tokens": 64})
        return 200, completion("[[B]]")

    with FakeServer(responder) as server:
        judge = client(make_judge(server.base_url, empty_retry=128), server, tmp_path)
        assert judge.judge("Which answer is better?") == "B"
    assert [body["max_tokens"] for body in server.bodies] == [64, 128]


def test_transport_errors_are_retried_and_client_errors_are_not(tmp_path):
    with FakeServer(
        lambda body, index: (503, {"error": "busy"}) if index == 0 else (200, completion("[[A]]"))
    ) as server:
        assert client(make_judge(server.base_url), server, tmp_path, transport_retries=2).judge("prompt") == "A"
        assert len(server.bodies) == 2

    with FakeServer(lambda body, index: (400, {"error": "bad request"})) as server:
        with pytest.raises(JudgeRequestError):
            client(make_judge(server.base_url), server, tmp_path, transport_retries=3).generate("prompt")
        assert len(server.bodies) == 1


def test_unknown_retries_follow_the_spec(tmp_path):
    with FakeServer(lambda body, index: (200, completion("no verdict here"))) as server:
        judge = client(make_judge(server.base_url, unknown_retries=2), server, tmp_path)
        assert judge.judge("prompt") == "UNKNOWN"
        assert len(server.bodies) == 3


def test_every_request_is_logged_with_its_answer(tmp_path):
    with FakeServer(lambda body, index: (200, completion("no verdict here"))) as server:
        client(make_judge(server.base_url, unknown_retries=1), server, tmp_path).judge("prompt")
    logged = read_rows(tmp_path / "raw" / "test.jsonl")
    assert [row["content"] for row in logged] == ["no verdict here", "no verdict here"]
    assert all(row["request"] == {"model": MODEL, "max_tokens": 64, "temperature": 0.0, "seed": 0} for row in logged)


def pool_row(idx: int, model: str) -> dict:
    return {
        "idx": idx,
        "completion_model": model,
        "question": f"question {idx}",
        "reference_answer": f"reference {idx}",
        "answer": f"answer of {model} to {idx}",
        "answer_sha256": f"sha-{idx}-{model}",
        "word_len": 7,
    }


def test_scoring_resumes_and_asks_an_unreadable_cell_again(tmp_path, calm):
    """A stopped run leaves scored cells, and cells with no score. Only the second kind is asked again,
    and the new rows go after the old ones."""
    pool = tmp_path / "pool.jsonl"
    write_rows(pool, [pool_row(idx, model) for idx in (0, 1) for model in ("fake_judge", "other")])
    run_dir = tmp_path / "score"
    scored = {"idx": 0, "completion_model": "fake_judge", "judge_model": "fake_judge", "score": 3.0}
    write_rows(run_dir / "scores.jsonl", [scored, {**scored, "completion_model": "other", "score": None}])
    asked = []

    def transport(payload):
        asked.append(payload["messages"][-1]["content"])
        return completion("Rating: [[7]]")

    summary = run_scoring(
        judge=make_judge("http://unused/v1"),
        decoding="greedy",
        paths=PathsSpec(runs_dir=str(tmp_path / "runs"), response_pool_file=str(pool)),
        workers=2,
        model_paradigms={"fake_judge": "autoregressive", "other": "diffusion"},
        run_dir=run_dir,
        transport=transport,
        **settings(tmp_path),
    )
    assert len(asked) == 3 and not any("answer of fake_judge to 0" in prompt for prompt in asked)
    assert (summary["status"], summary["cells"], summary["scored"], summary["written_now"]) == ("completed", 4, 4, 3)
    rows = read_rows(run_dir / "scores.jsonl")
    assert [row["score"] for row in rows] == [3.0, None, 7.0, 7.0, 7.0]
    assert {(row["is_self"], row["is_same_paradigm_nonself"]) for row in rows[2:]} == {(True, False), (False, False)}
