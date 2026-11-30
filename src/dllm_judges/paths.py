# SPDX-FileCopyrightText: 2026 Mirko Casu
#
# SPDX-License-Identifier: MIT

"""Folders of the repository and of the local copy of the CALM benchmark."""

from __future__ import annotations

import os
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
REPO_ROOT = PACKAGE_DIR.parents[1]
DATA_DIR = REPO_ROOT / "data"
CALM_DIR = Path(os.getenv("CALM_DATASET_DIR", str(DATA_DIR / "benchmarks" / "LLM-Judge-Bias-Dataset")))


def repo_path(value: str | Path) -> Path:
    """`value` itself if it is absolute, otherwise `value` inside the repository."""
    path = Path(value)
    return path if path.is_absolute() else REPO_ROOT / path
