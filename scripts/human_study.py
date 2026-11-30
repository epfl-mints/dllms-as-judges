#!/usr/bin/env python3

# SPDX-FileCopyrightText: 2026 Mirko Casu
#
# SPDX-License-Identifier: MIT

"""The human study of the paper: build the pairwise tasks that the annotators compared.

    python scripts/human_study.py

It needs CALM_DATASET_DIR, because the questions are CALM's. The settings are in
configs/human_study.yaml, and the command line can change any of them. The agreement numbers of
the paper come from `analysis/human_agreement.py`, which reads `data/human_annotations.jsonl`.
"""

from __future__ import annotations

import hydra
from omegaconf import DictConfig

from dllm_judges.human_study import build_tasks
from dllm_judges.paths import repo_path


@hydra.main(version_base=None, config_path="../configs", config_name="human_study")
def main(cfg: DictConfig) -> None:
    """Build the pairwise tasks from the response pool (120 tasks in the paper)."""
    tasks_path = repo_path(cfg.tasks_path)
    rows = build_tasks(
        repo_path(cfg.response_pool_path),
        tasks_path,
        prompts=None if int(cfg.prompts) < 0 else int(cfg.prompts),
        cycle_order=list(cfg.cycle_order),
    )
    print(f"built {len(rows)} tasks -> {tasks_path}")


if __name__ == "__main__":
    main()
