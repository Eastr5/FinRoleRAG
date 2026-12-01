"""
统一实验追踪工具.

标准化:
- run 目录命名
- artifact 命名
- checkpoint 快照
- manifest 与 state 文件
"""

from __future__ import annotations

import json
import re
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any


def configure_utf8_output() -> None:
    """Prefer UTF-8 console output on Windows to avoid mojibake."""
    for stream_name in ("stdout", "stderr"):
        stream = getattr(sys, stream_name, None)
        if stream and hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")


def slugify(value: str | None) -> str:
    """Convert free-form text to a stable snake_case-like slug."""
    if not value:
        return "unknown"
    normalized = re.sub(r"[^a-zA-Z0-9]+", "_", value.strip().lower())
    normalized = re.sub(r"_+", "_", normalized).strip("_")
    return normalized or "unknown"


def utc_timestamp() -> str:
    """Return a stable UTC timestamp for naming."""
    return datetime.utcnow().strftime("%Y%m%d_%H%M%S")


def checkpoint_timestamp() -> str:
    """Return a millisecond-level timestamp for checkpoint filenames."""
    return datetime.utcnow().strftime("%Y%m%d_%H%M%S") + f"_{int(time.time() * 1000) % 1000:03d}"


def write_json(file_path: Path, payload: Any) -> Path:
    """Write JSON to disk with UTF-8 and pretty indentation."""
    file_path.parent.mkdir(parents=True, exist_ok=True)
    with file_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
    return file_path


def read_json(file_path: Path) -> Any:
    """Read JSON from disk."""
    with file_path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def build_run_dir_name(
    stage: str,
    dataset: str,
    method_tag: str,
    model: str | None = None,
    run_name: str | None = None,
) -> str:
    """Build a standardized run directory name."""
    parts = [utc_timestamp(), slugify(stage), slugify(dataset), slugify(method_tag)]
    if model:
        parts.append(slugify(model))
    if run_name:
        parts.append(slugify(run_name))
    return "_".join(parts)


class ExperimentTracker:
    """Filesystem-based experiment tracker with artifacts and checkpoints."""

    def __init__(
        self,
        run_dir: str | Path,
        *,
        stage: str,
        dataset: str,
        method_tag: str,
        model: str | None = None,
        run_name: str | None = None,
        command: list[str] | None = None,
        extra_config: dict[str, Any] | None = None,
    ) -> None:
        self.run_dir = Path(run_dir)
        self.stage = stage
        self.dataset = dataset
        self.method_tag = method_tag
        self.model = model
        self.run_name = run_name
        self.command = command or []
        self.extra_config = extra_config or {}

        self.artifacts_dir = self.run_dir / "artifacts"
        self.checkpoints_dir = self.run_dir / "checkpoints"
        self.logs_dir = self.run_dir / "logs"
        self.manifest_path = self.run_dir / "run_manifest.json"
        self.state_path = self.run_dir / "run_state.json"

        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)
        self.checkpoints_dir.mkdir(parents=True, exist_ok=True)
        self.logs_dir.mkdir(parents=True, exist_ok=True)

        if not self.manifest_path.exists():
            write_json(
                self.manifest_path,
                {
                    "stage": self.stage,
                    "dataset": self.dataset,
                    "method_tag": self.method_tag,
                    "model": self.model,
                    "run_name": self.run_name,
                    "created_at_utc": datetime.utcnow().isoformat() + "Z",
                    "command": self.command,
                    "extra_config": self.extra_config,
                    "paths": {
                        "run_dir": str(self.run_dir),
                        "artifacts_dir": str(self.artifacts_dir),
                        "checkpoints_dir": str(self.checkpoints_dir),
                        "logs_dir": str(self.logs_dir),
                    },
                },
            )

        self.update_state("initialized", {})

    @classmethod
    def create(
        cls,
        project_root: str | Path,
        *,
        stage: str,
        dataset: str,
        method_tag: str,
        model: str | None = None,
        run_name: str | None = None,
        run_dir: str | Path | None = None,
        command: list[str] | None = None,
        extra_config: dict[str, Any] | None = None,
    ) -> "ExperimentTracker":
        from finrolerag.config.paths import RESULTS_DIR

        base_dir = Path(project_root) / "results" / "runs" if Path(project_root).name == "FinRoleRAG" else RESULTS_DIR / "runs"
        resolved_run_dir = (
            Path(run_dir)
            if run_dir
            else base_dir
            / build_run_dir_name(
                stage=stage,
                dataset=dataset,
                method_tag=method_tag,
                model=model,
                run_name=run_name,
            )
        )
        return cls(
            resolved_run_dir,
            stage=stage,
            dataset=dataset,
            method_tag=method_tag,
            model=model,
            run_name=run_name,
            command=command,
            extra_config=extra_config,
        )

    def update_state(self, status: str, payload: dict[str, Any] | None = None) -> None:
        """Update the latest state file for quick inspection."""
        data = {
            "status": status,
            "stage": self.stage,
            "dataset": self.dataset,
            "method_tag": self.method_tag,
            "model": self.model,
            "updated_at_utc": datetime.utcnow().isoformat() + "Z",
            "payload": payload or {},
        }
        write_json(self.state_path, data)

    def artifact_path(self, filename: str) -> Path:
        """Return the canonical artifact path for a file."""
        return self.artifacts_dir / filename

    def artifact_exists(self, filename: str) -> bool:
        """Check whether an artifact already exists."""
        return self.artifact_path(filename).exists()

    def save_artifact(self, filename: str, payload: Any) -> Path:
        """Save an artifact into the standardized artifacts directory."""
        path = self.artifact_path(filename)
        if path.suffix.lower() == ".json":
            write_json(path, payload)
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("w", encoding="utf-8") as handle:
                handle.write(str(payload))
        return path

    def save_checkpoint(self, name: str, payload: dict[str, Any] | None = None) -> Path:
        """Write a timestamped checkpoint snapshot."""
        filename = f"{checkpoint_timestamp()}_{slugify(name)}.json"
        data = {
            "name": name,
            "stage": self.stage,
            "dataset": self.dataset,
            "method_tag": self.method_tag,
            "model": self.model,
            "created_at_utc": datetime.utcnow().isoformat() + "Z",
            "payload": payload or {},
        }
        checkpoint_path = write_json(self.checkpoints_dir / filename, data)
        self.update_state("running", {"last_checkpoint": checkpoint_path.name, **(payload or {})})
        return checkpoint_path

    def finalize(self, status: str, payload: dict[str, Any] | None = None) -> None:
        """Mark the run as completed or failed."""
        final_payload = payload or {}
        self.save_checkpoint(f"run_{status}", final_payload)
        self.update_state(status, final_payload)
