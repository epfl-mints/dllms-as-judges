# SPDX-FileCopyrightText: 2026 Mirko Casu
#
# SPDX-License-Identifier: MIT

"""SIGTERM must unwind like Ctrl-C, so `finally` blocks stop the inference server."""

from __future__ import annotations

import os
import signal

import pytest

from dllm_judges.runner.signals import exit_cleanly_on_sigterm


def test_sigterm_raises_keyboard_interrupt_and_runs_finally():
    previous = signal.getsignal(signal.SIGTERM)
    cleaned = []
    try:
        exit_cleanly_on_sigterm()
        with pytest.raises(KeyboardInterrupt):
            try:
                os.kill(os.getpid(), signal.SIGTERM)
                for _ in range(1000):
                    pass
            finally:
                cleaned.append(True)
    finally:
        signal.signal(signal.SIGTERM, previous)
    assert cleaned == [True]
