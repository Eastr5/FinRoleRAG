"""Local configuration for question-only guaranteed-party extraction."""
from __future__ import annotations

import ipaddress
import os
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import RLock
from urllib.parse import urlsplit

from .llm import clean_api_key, is_no_auth_endpoint
from .paths import env_values

DEFAULT_MODEL = "deepseek-v4-1-flash-1017"
_KEYS = ("GUARANTEE_SUBJECT_ENABLED", "MISTRAL_BASE_URL", "GUARANTEE_SUBJECT_MODEL", "MISTRAL_API_KEY")
_lock = RLock()


def is_loopback(host):
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def endpoint(value):
    value = value.strip().rstrip("/")
    if value:
        url = urlsplit(value)
        if (url.scheme not in {"http", "https"} or not url.hostname or url.username is not None
                or url.password is not None or url.query or url.fragment or "\\" in value
                or any(c.isspace() or not c.isprintable() for c in value)):
            raise ValueError("请填写完整的 HTTP(S) 接口地址，凭据请填入密钥栏。")
        if url.port == 0:
            raise ValueError("接口端口无效。")
    return value


@dataclass(frozen=True)
class SubjectSettings:
    enabled: bool
    base_url: str
    model: str
    api_key: str = field(repr=False)

    @property
    def ready(self):
        return bool(self.enabled and self.base_url and self.model and
                    (self.api_key or is_no_auth_endpoint(self.base_url)))

    def public(self):
        return {"enabled": self.enabled, "base_url": self.base_url, "model": self.model,
                "has_key": bool(self.api_key), "ready": self.ready}


def subject_settings():
    with _lock:
        try:
            base = endpoint(os.getenv("MISTRAL_BASE_URL", ""))
        except ValueError:
            base = ""
        return SubjectSettings(os.getenv("GUARANTEE_SUBJECT_ENABLED", "1").strip().lower() in {"1", "true", "yes", "on"},
                               base, os.getenv("GUARANTEE_SUBJECT_MODEL", DEFAULT_MODEL).strip(),
                               clean_api_key(os.getenv("MISTRAL_API_KEY")))


def save_subject_settings(path: Path, *, enabled: bool, base_url: str, model: str, api_key: str | None = None):
    """None retains a key only for the same endpoint. An empty string clears it."""
    base_url, model = endpoint(base_url), model.strip()
    if not model or any(c.isspace() or not c.isprintable() for c in model):
        raise ValueError("请填写有效的模型 ID。")
    if api_key is not None and any(c.isspace() or not c.isprintable() for c in api_key.strip()):
        raise ValueError("密钥中不能包含空白或控制字符。")
    with _lock:
        current = subject_settings()
        if api_key is None:
            api_key = current.api_key if base_url == current.base_url else ""
        values = {"GUARANTEE_SUBJECT_ENABLED": "1" if enabled else "0", "MISTRAL_BASE_URL": base_url,
                  "GUARANTEE_SUBJECT_MODEL": model, "MISTRAL_API_KEY": clean_api_key(api_key)}
        raw = path.read_bytes().decode("utf-8") if path.exists() else ""
        bom = "\ufeff" if raw.startswith("\ufeff") else ""
        raw = raw[len(bom):]
        newline = "\r\n" if "\r\n" in raw else "\n"
        lines, seen = [], set()
        for line in raw.splitlines(keepends=True):
            key, sep, _ = line.partition("=")
            key = key.strip()
            if not sep or key not in values:
                lines.append(line)
            elif key not in seen:
                lines.append(f"{key}={values[key]}{newline}")
                seen.add(key)
        if lines and not lines[-1].endswith(("\n", "\r")):
            lines.append(newline)
        lines.extend(f"{k}={v}{newline}" for k, v in values.items() if k not in seen)
        staged = None
        try:
            with NamedTemporaryFile(dir=path.parent, delete=False) as temp:
                staged = Path(temp.name)
                temp.write((bom + "".join(lines)).encode("utf-8"))
            os.replace(staged, path)
        finally:
            if staged is not None:
                staged.unlink(missing_ok=True)
        os.environ.update(values)
        return subject_settings()


class SubjectEnvironment:
    """Synchronize just the four managed values, keeping startup shell overrides until a UI save."""
    def __init__(self, path):
        self.path = path
        self.inherited = set(_KEYS).intersection(os.environ)
        self.previous = {}

    def sync(self):
        with _lock:
            current = env_values(self.path)
            for key in _KEYS:
                if key not in self.inherited and current.get(key) != self.previous.get(key):
                    if key in current:
                        os.environ[key] = current[key]
                    else:
                        os.environ.pop(key, None)
            self.previous = {key: current[key] for key in _KEYS if key in current}
            return subject_settings()

    def save(self, **values):
        with _lock:
            self.sync()
            saved = save_subject_settings(self.path, **values)
            self.inherited.clear()
            self.previous = {key: os.environ[key] for key in _KEYS}
            return saved
