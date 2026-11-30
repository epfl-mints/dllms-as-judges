# SPDX-FileCopyrightText: 2026 Mirko Casu
#
# SPDX-License-Identifier: MIT

"""Where each run comes from: environment, code, model files and the attempts made in a run folder."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import platform
import shutil
import socket
import subprocess
import sys
from pathlib import Path
from typing import Any

from ..paths import CALM_DIR, PACKAGE_DIR, REPO_ROOT
from .specs import LOCAL_RUNTIMES, JudgeSpec

TRACKED_PACKAGES = ("vllm", "torch", "transformers", "hydra-zen", "hydra-core", "omegaconf", "requests")
MODEL_FILES_TO_HASH = (
    "config.json",
    "generation_config.json",
    "chat_template.jinja",
    "tokenizer_config.json",
    "tokenizer.json",
)


def write_json(path: Path, value: Any) -> None:
    """Write JSON to a temporary file and rename it, so that a reader never sees half a file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def tree_digest(root: Path) -> dict[str, Any] | None:
    """The sha256 of the sorted (relative path, file sha256) pairs of the files under `root`, caches left out."""
    if not root.is_dir():
        return None
    entries = []
    for path in sorted(root.rglob("*")):
        if path.is_file() and "__pycache__" not in path.parts and path.suffix != ".pyc":
            entries.append(f"{path.relative_to(root).as_posix()}\t{sha256_file(path)}")
    return {"files": len(entries), "sha256": hashlib.sha256("\n".join(entries).encode("utf-8")).hexdigest()}


def _run(argv: list[str]) -> str | None:
    if shutil.which(argv[0]) is None and not Path(argv[0]).exists():
        return None
    try:
        result = subprocess.run(argv, capture_output=True, text=True, timeout=120, check=True)
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout.strip()


def environment_snapshot() -> dict[str, Any]:
    packages = {}
    for name in TRACKED_PACKAGES:
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    gpus = _run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"])
    return {
        "python": sys.version.split()[0],
        "executable": sys.executable,
        "platform": platform.platform(),
        "hostname": socket.gethostname(),
        "client_packages": packages,
        "gpus": gpus.splitlines() if gpus else [],
    }


def server_runtime_version(spec: JudgeSpec) -> dict[str, Any] | None:
    """The version of the server package and the package list of the judge's environment."""
    if spec.runtime not in LOCAL_RUNTIMES:
        return None
    runtime = LOCAL_RUNTIMES[spec.runtime]
    env_dir = Path(str(spec.server_env_dir))
    version = _run([str(env_dir / "bin" / runtime.program), *runtime.version])
    freeze = env_dir.parent / f"{env_dir.name}.freeze.txt"
    return {
        "runtime": spec.runtime,
        "server_env_dir": str(env_dir),
        "version": version,
        "freeze_file": str(freeze) if freeze.is_file() else None,
        "freeze_sha256": sha256_file(freeze) if freeze.is_file() else None,
    }


def model_provenance(spec: JudgeSpec) -> dict[str, Any]:
    """The provider and model name of an API judge, or the hashes of the config files of a local model."""
    if spec.runtime not in LOCAL_RUNTIMES:
        return {"provider_base_url": spec.base_url, "provider_model": spec.model}
    model_dir = Path(str(spec.model_dir))
    return {
        "model_dir": str(model_dir),
        "file_sha256": {
            name: sha256_file(model_dir / name) for name in MODEL_FILES_TO_HASH if (model_dir / name).is_file()
        },
    }


def code_provenance() -> dict[str, Any]:
    """The git commit of the repository, if there is one, and a digest of the package files."""
    status = _run(["git", "-C", str(REPO_ROOT), "status", "--porcelain"])
    return {
        "repo_root": str(REPO_ROOT),
        "git_commit": _run(["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"]),
        "git_uncommitted_paths": None if status is None else len(status.splitlines()),
        "dllm_judges_tree": tree_digest(PACKAGE_DIR),
    }


def calm_provenance() -> dict[str, Any]:
    """The copy of CALM behind a run: its git commit, if it is a clone, and the sha256 of promptTemplate.py.

    The runner imports promptTemplate.py as code, so a run records which file it was.
    """
    template = CALM_DIR / "promptTemplate.py"
    is_clone = (CALM_DIR / ".git").exists()
    return {
        "calm_dir": str(CALM_DIR),
        "git_commit": _run(["git", "-C", str(CALM_DIR), "rev-parse", "HEAD"]) if is_clone else None,
        "prompt_template_sha256": sha256_file(template) if template.is_file() else None,
    }


class RunManifest:
    """The `manifest.json` of a run folder. It has one entry per attempt, so a resumed run keeps its history."""

    def __init__(self, path: Path):
        self.path = path
        if path.is_file():
            self.data = json.loads(path.read_text(encoding="utf-8"))
        else:
            self.data = {"schema_version": 1, "attempts": []}

    def start_attempt(self, info: dict[str, Any], started_at: str) -> int:
        self.data["attempts"].append({"started_at": started_at, "status": "running", **info})
        write_json(self.path, self.data)
        return len(self.data["attempts"]) - 1

    def finish_attempt(self, index: int, finished_at: str, status: str, **extra: Any) -> None:
        self.data["attempts"][index].update({"finished_at": finished_at, "status": status, **extra})
        write_json(self.path, self.data)
