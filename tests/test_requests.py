# SPDX-FileCopyrightText: 2026 Mirko Casu
#
# SPDX-License-Identifier: MIT

"""The requests the runner sends for each judge: messages, token cap and sampling fields.

The first run of the two API judges used older clients that are no longer in the repository.
Before the release, a test checked that the runner sends the same requests as those clients;
the payloads below are the ones it checked.
"""

from __future__ import annotations

import itertools

import pytest
from hydra_zen import instantiate

from dllm_judges.biases import BIASES
from dllm_judges.protocol import MESSAGE_FORMATS, ar_chat_messages
from dllm_judges.runner import conf
from dllm_judges.runner.judge import build_payload

SAMPLING = {"temperature", "top_p", "top_k", "seed"}


def all_prompts(bias_prompts):
    return list(itertools.chain.from_iterable(bias_prompts.values()))


def judge_spec(key):
    return instantiate(conf.JUDGES[key])


def payload(spec, messages, decoding="calm"):
    """The request body of the judge for these messages, with its own token cap."""
    return build_payload(spec, spec.decodings[decoding], messages, spec.max_tokens)


def test_every_bias_produced_prompts(bias_prompts):
    assert set(bias_prompts) == set(BIASES)
    assert all(len(prompts) >= 6 for prompts in bias_prompts.values())


@pytest.mark.parametrize(("key", "model"), [("claudehaiku45", "anthropic/claude-haiku-4.5"), ("mercury2", "mercury-2")])
def test_api_judges_send_the_messages_the_cap_and_the_temperature(key, model, bias_prompts):
    spec = judge_spec(key)
    for prompt in all_prompts(bias_prompts):
        messages = ar_chat_messages(prompt)
        assert payload(spec, messages) == {
            "model": model,
            "messages": messages,
            "max_tokens": 512,
            "temperature": 0.7,
        }
    assert spec.unknown_retries == 0


def test_mercury_asks_an_empty_reasoning_answer_again_with_2048_tokens():
    assert judge_spec("mercury2").empty_retry_max_tokens == 2048
    assert judge_spec("claudehaiku45").empty_retry_max_tokens is None


def test_nemotron_reasons_and_gets_16384_tokens(bias_prompts):
    spec = judge_spec("nemotron3super120b")
    for prompt in all_prompts(bias_prompts):
        body = payload(spec, ar_chat_messages(prompt))
        assert body["messages"] == ar_chat_messages(prompt)
        assert (body["max_tokens"], body["temperature"]) == (16384, 0.7)
        assert body["chat_template_kwargs"] == {"enable_thinking": True}
    assert spec.unknown_retries == 2


def test_llada_gets_the_prompt_as_one_user_turn(bias_prompts):
    spec = judge_spec("llada21flash")
    assert spec.message_format == "raw_user"
    for prompt in all_prompts(bias_prompts):
        messages = MESSAGE_FORMATS[spec.message_format](prompt)
        assert messages == [{"role": "user", "content": prompt.strip()}]
        assert payload(spec, messages)["max_tokens"] == 16384


@pytest.mark.parametrize("key", ["gemma426b", "diffusiongemma"])
def test_gemma_pair_uses_the_chat_messages_and_2048_tokens(key, bias_prompts):
    spec = judge_spec(key)
    assert spec.message_format == "ar_chat"
    assert (spec.max_tokens, spec.unknown_retries) == (2048, 0)
    for prompt in all_prompts(bias_prompts):
        body = payload(spec, ar_chat_messages(prompt))
        assert set(body) - {"model", "messages", "max_tokens", "temperature"} <= {"chat_template_kwargs"}


@pytest.mark.parametrize(
    ("key", "decoding"), [(k, d) for k in conf.JUDGES for d in list(instantiate(conf.JUDGES[k]).decodings)[1:]]
)
def test_decodings_of_a_judge_differ_only_in_sampling_fields(key, decoding, bias_prompts):
    spec = judge_spec(key)
    first = next(iter(spec.decodings))
    for prompt in all_prompts(bias_prompts):
        messages = MESSAGE_FORMATS[spec.message_format](prompt)
        expected = payload(spec, messages, first)
        body = payload(spec, messages, decoding)
        assert {k: v for k, v in body.items() if k not in SAMPLING} == {
            k: v for k, v in expected.items() if k not in SAMPLING
        }
