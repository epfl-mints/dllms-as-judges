# SPDX-FileCopyrightText: 2026 Mirko Casu
#
# SPDX-License-Identifier: MIT

"""The runner of the judging runs of the paper.

It holds one client for every OpenAI-compatible endpoint (vLLM, SGLang, OpenRouter,
Inception), the local inference servers, the decoding of each judge and the provenance
of every run. The CALM protocol itself is in `dllm_judges.protocol`, `dllm_judges.calm`
and `dllm_judges.biases`.

    python -m dllm_judges.runner.evaluate judge=<key> decoding=calm samples=full
    python -m dllm_judges.runner.score    judge=<key> decoding=calm
"""
