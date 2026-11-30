# SPDX-FileCopyrightText: 2026 Mirko Casu
#
# SPDX-License-Identifier: MIT

"""The command line of the two tasks: Hydra builds the config and the run folder, and the task
runs in that folder."""

from __future__ import annotations

import functools
import sys
from pathlib import Path
from typing import Any

from hydra.core.hydra_config import HydraConfig
from hydra_zen import instantiate, zen

from .conf import JUDGES, build_store
from .signals import exit_cleanly_on_sigterm
from .tasks import run_evaluation, run_scoring

TASKS = {"evaluate": run_evaluation, "score": run_scoring}


def task_in(run_dir: Path, task: str) -> Any:
    """The task as a hydra-zen function: it reads its arguments from a config and runs in `run_dir`."""
    return zen(functools.partial(TASKS[task], run_dir=run_dir))


def usage(description: str) -> str:
    """What `--help` prints: the description of the task, then the judges with their decodings."""
    width = max(map(len, JUDGES))
    judges = [f"  {key:<{width}}  {', '.join(instantiate(JUDGES[key]).decodings)}" for key in sorted(JUDGES)]
    return "\n".join(
        [
            description.strip(),
            "",
            "Judges and their decodings:",
            *judges,
            "",
            "Any other setting is a Hydra override, such as judge.max_tokens=1024.",
            "With a judge and a decoding, --cfg job prints the whole config.",
        ]
    )


def main(task: str, description: str) -> None:
    """Run `task` with the config that Hydra builds from the command line, in Hydra's run folder.
    `--help` prints `usage(description)`: Hydra's own help needs a judge before it can print."""
    if {"--help", "-h"} & set(sys.argv[1:]):
        print(usage(description))
        return
    exit_cleanly_on_sigterm()
    build_store(task).add_to_hydra_store(overwrite_ok=True)

    def in_run_folder(zen_cfg: Any) -> dict[str, Any]:
        return task_in(Path(HydraConfig.get().runtime.output_dir), task)(zen_cfg)

    zen(in_run_folder).hydra_main(config_name=task, config_path=None, version_base="1.3")
