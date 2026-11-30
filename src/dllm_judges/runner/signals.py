# SPDX-FileCopyrightText: 2026 Mirko Casu
#
# SPDX-License-Identifier: MIT

"""Signal handling for the entry points.

Python ends on SIGTERM without running `finally` blocks, which would leave the local
inference server running and the run manifest marked "running". Turning SIGTERM into
KeyboardInterrupt makes it behave like Ctrl-C: the server is stopped and the attempt
is recorded as failed.
"""

from __future__ import annotations

import signal
from types import FrameType


def _raise_keyboard_interrupt(signum: int, frame: FrameType | None) -> None:
    raise KeyboardInterrupt(f"received signal {signal.Signals(signum).name}")


def exit_cleanly_on_sigterm() -> None:
    signal.signal(signal.SIGTERM, _raise_keyboard_interrupt)
