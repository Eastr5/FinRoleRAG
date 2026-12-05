"""Content identities and atomic output for benchmark runs."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile


def fingerprint(*values) -> str:
    data = json.dumps(values, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def public_model(config: dict) -> tuple[str, str]:
    return config["model"], config["base_url"]


def code_fingerprint(*paths: Path) -> str:
    return fingerprint(
        *(hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest() for path in paths)
    )


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = NamedTemporaryFile(mode="w", encoding="utf-8", newline="\n", dir=path.parent, delete=False)
    tmp_path = Path(tmp.name)
    try:
        with tmp:
            json.dump(value, tmp, ensure_ascii=False, indent=2, allow_nan=False)
        os.replace(tmp_path, path)
    finally:
        tmp_path.unlink(missing_ok=True)
