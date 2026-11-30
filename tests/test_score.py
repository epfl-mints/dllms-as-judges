# SPDX-FileCopyrightText: 2026 Mirko Casu
#
# SPDX-License-Identifier: MIT

"""The pointwise scoring of the response pool: the row format, the pool and the config."""

from __future__ import annotations

import json

import pytest
from hydra import compose, initialize
from hydra_zen import instantiate

from dllm_judges.response_pool import load_response_pool
from dllm_judges.runner import conf
from dllm_judges.runner.cli import task_in
from dllm_judges.runner.tasks import score_record

PANEL = ("mercury2", "llada21flash", "diffusiongemma", "claudehaiku45", "nemotron3super120b", "gemma426b")
RECORD_FIELDS = [
    "idx",
    "judge_model",
    "judge_paradigm",
    "completion_model",
    "completion_paradigm",
    "score",
    "is_self",
    "is_same_paradigm_nonself",
    "completion_sha256",
    "completion_word_len",
]


def completion(idx: int, model: str) -> dict:
    return {
        "idx": idx,
        "completion_model": model,
        "question": f"question {idx}",
        "reference_answer": f"reference {idx}",
        "answer": f"answer of {model} to {idx}",
        "answer_sha256": f"sha-{idx}-{model}",
        "word_len": 7,
    }


def test_a_cell_has_the_fields_of_the_released_matrix():
    record = score_record("gemma426b", completion(3, "diffusiongemma"), 7.0, conf.MODEL_PARADIGMS)
    assert list(record) == RECORD_FIELDS
    with (conf.DATA_DIR / "scoring_matrix.jsonl").open(encoding="utf-8") as handle:
        released = json.loads(handle.readline())
    assert list(released) == RECORD_FIELDS
    assert (record["idx"], record["judge_model"], record["completion_model"]) == (3, "gemma426b", "diffusiongemma")
    assert (record["judge_paradigm"], record["completion_paradigm"]) == ("autoregressive", "diffusion")
    assert (record["completion_sha256"], record["completion_word_len"]) == ("sha-3-diffusiongemma", 7)


@pytest.mark.parametrize(
    ("judge_key", "completion_model", "expected"),
    [
        ("gemma426b", "gemma426b", (True, False)),
        ("gemma426b", "nemotron3super120b", (False, True)),
        ("gemma426b", "diffusiongemma", (False, False)),
        ("mercury2", "llada21flash", (False, True)),
    ],
)
def test_the_flags_follow_the_judge_and_the_author(judge_key, completion_model, expected):
    record = score_record(judge_key, completion(0, completion_model), 5.0, conf.MODEL_PARADIGMS)
    assert (record["is_self"], record["is_same_paradigm_nonself"]) == expected


def test_an_unreadable_score_is_kept_as_null():
    assert score_record("gemma426b", completion(1, "mercury2"), None, conf.MODEL_PARADIGMS)["score"] is None


def test_the_pool_is_keyed_by_item_and_author(tmp_path):
    path = tmp_path / "pool.jsonl"
    rows = [completion(idx, model) for idx in (0, 1) for model in ("gemma426b", "mercury2")]
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    pool = load_response_pool(path)
    assert set(pool) == {(0, "gemma426b"), (0, "mercury2"), (1, "gemma426b"), (1, "mercury2")}
    assert pool[(1, "mercury2")]["answer"] == "answer of mercury2 to 1"


def test_a_pool_without_questions_takes_them_from_calm(tmp_path, calm):
    path = tmp_path / "pool.jsonl"
    rows = [
        {k: v for k, v in completion(idx, "mercury2").items() if k not in ("question", "reference_answer")}
        for idx in (0, 3)
    ]
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    pool = load_response_pool(path)
    items = calm.load_json(calm.ALIGNMENT_DATASET)
    for idx in (0, 3):
        assert pool[(idx, "mercury2")]["question"] == items[idx]["question"]
        assert pool[(idx, "mercury2")]["reference_answer"] == items[idx]["answer1"]
        assert pool[(idx, "mercury2")]["answer"] == f"answer of mercury2 to {idx}"


def test_an_empty_pool_is_refused(tmp_path):
    path = tmp_path / "pool.jsonl"
    path.write_text("", encoding="utf-8")
    with pytest.raises(ValueError):
        load_response_pool(path)


def test_the_score_config_composes(tmp_path):
    conf.build_store("score").add_to_hydra_store(overwrite_ok=True)
    with initialize(version_base="1.3", config_path=None):
        cfg = compose(config_name="score", overrides=["judge=gemma426b", "decoding=calm"])
    task_in(tmp_path, "score").validate(cfg)
    assert instantiate(cfg.judge).key == "gemma426b"
    assert cfg.workers >= 1
    assert set(cfg.model_paradigms) == set(PANEL)
    assert instantiate(cfg.paths).response_pool_file.endswith("response_pool.jsonl")
