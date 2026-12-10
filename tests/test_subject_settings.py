"""Local settings and the guaranteed-party policy through the public workbench entry points."""
import asyncio
import json
import os
from pathlib import Path
from unittest.mock import AsyncMock

import pytest

from finrolerag.config import subject_settings as config
from finrolerag.workbench import engine
from finrolerag.workbench.retrieval import Library

ROOT = Path(__file__).resolve().parents[1]
PROBES = ROOT / "探索性分析/guarantee_2024/work/borrower_routing_cases.json"


@pytest.fixture(autouse=True)
def isolated_environment(monkeypatch):
    values = {k: v for k, v in os.environ.items() if k not in config._KEYS}
    monkeypatch.setattr(os, "environ", values)


@pytest.fixture(scope="module")
def library(tmp_path_factory):
    return Library(ROOT / "data", tmp_path_factory.mktemp("subject-index"))


def test_settings_sync_and_atomic_failure(tmp_path, monkeypatch):
    file = tmp_path / ".env"
    file.write_bytes(b"# keep\r\nOTHER='unchanged'\r\nMISTRAL_BASE_URL=http://localhost:7000/v1\r\n")
    store = config.SubjectEnvironment(file)
    assert store.sync().ready
    saved = store.save(enabled=True, base_url="https://one.example/v1", model="model-a", api_key="example-key")
    assert saved.ready and "example-key" not in repr(saved)
    assert os.environ["MISTRAL_API_KEY"] == "example-key"
    assert file.read_bytes().startswith(b"# keep\r\nOTHER='unchanged'\r\n")
    assert b"\n" not in file.read_bytes().replace(b"\r\n", b"")
    before = file.read_bytes()
    def fail(*_):
        raise OSError("read only")
    with monkeypatch.context() as m:
        m.setattr(config.os, "replace", fail)
        with pytest.raises(OSError):
            store.save(enabled=False, base_url="https://two.example/v1", model="model-b")
    assert file.read_bytes() == before and config.subject_settings() == saved
    # A direct edit (or removal) is picked up by the next read.
    file.write_bytes(before.replace(b"model-a", b"model-b").replace(b"GUARANTEE_SUBJECT_ENABLED=1", b"GUARANTEE_SUBJECT_ENABLED=0"))
    assert store.sync().model == "model-b" and not store.sync().ready
    file.unlink()
    assert not store.sync().base_url and not store.sync().api_key


def test_startup_environment_precedes_file(tmp_path, monkeypatch):
    path = tmp_path / ".env"
    path.write_text("GUARANTEE_SUBJECT_MODEL=file-model\n", encoding="utf-8")
    monkeypatch.setenv("GUARANTEE_SUBJECT_MODEL", "shell-model")
    assert config.SubjectEnvironment(path).sync().model == "shell-model"


def test_settings_api_masks_preserves_and_clears_credentials(tmp_path, monkeypatch):
    api = pytest.importorskip("finrolerag.workbench.api")
    from fastapi.testclient import TestClient
    file = tmp_path / ".env"
    endpoint = "/api/settings/subjects"
    form = {"enabled": True, "base_url": "https://first.example/v1", "model": "new-model"}
    secret = "example-private-token"
    mock = AsyncMock(side_effect=AssertionError("Settings should not call a provider"))
    monkeypatch.setattr(engine, "call_llm_completion", mock)
    app = api.create_app(ROOT / "data", tmp_path, env_file=file)
    with TestClient(app, base_url="http://localhost", client=("127.0.0.1", 1234)) as web:
        assert web.get("/settings").status_code == 200 and web.get("/assets/settings.js").status_code == 200
        assert not web.get(endpoint).json()["ready"]
        first = web.put(endpoint, json={**form, "api_key": secret}, headers={"Origin": "http://localhost"})
        assert first.status_code == 200 and first.json()["ready"] and secret not in first.text
        assert web.get("/api/workspace").json()["models"]["subject"] == "new-model"
        assert web.put(endpoint, json=form).json()["has_key"]
        assert secret not in web.get(endpoint).text and web.get(endpoint).headers["cache-control"] == "no-store"
        for bad in ({"Origin": "http://other.example"}, {"Host": "other.example"}):
            assert web.put(endpoint, json={**form, "api_key": ""}, headers=bad).status_code == 403
        invalid = web.put(endpoint, json={**form, "model": {}, "api_key": secret})
        assert invalid.status_code == 422 and secret not in invalid.text
        changed = web.put(endpoint, json={**form, "base_url": "https://second.example/v1"}).json()
        assert not changed["ready"] and not changed["has_key"] and secret not in file.read_text()
        web.put(endpoint, json={**form, "api_key": secret})
        assert not web.put(endpoint, json={**form, "api_key": ""}).json()["has_key"]
        assert "subject" not in web.get("/api/workspace").json()["models"]
    mock.assert_not_called()
    with TestClient(app, base_url="http://localhost", client=("192.0.2.23", 1234)) as remote:
        assert remote.get(endpoint).status_code == 403
        assert remote.put(endpoint, json=form).status_code == 403


def test_real_queries_only_call_for_unresolved_roles(library, monkeypatch):
    cases = json.loads(PROBES.read_text(encoding="utf-8"))
    monkeypatch.setenv("MISTRAL_BASE_URL", "https://configured.example/v1")
    monkeypatch.setenv("MISTRAL_API_KEY", "subject-only")
    monkeypatch.setattr(engine, "capabilities", dict)
    predictions = {c["question"]: c["routed"] for c in cases if c["method"] == config.DEFAULT_MODEL}

    async def reply(url, key, model, prompt, temperature, **options):
        assert (url, key, model) == ("https://configured.example/v1", "subject-only", config.DEFAULT_MODEL)
        question = json.loads(prompt.removeprefix(engine.PROMPT))
        assert options["response_format"] == engine.FORMAT and not options["allow_redirects"]
        return json.dumps({"borrowers": predictions[question]})

    mock = AsyncMock(side_effect=reply)
    monkeypatch.setattr(engine, "call_llm_completion", mock)

    async def collect(q, mode="online", **kwargs):
        return [e async for e in engine.run(library, q, mode=mode, **kwargs)]

    for case in cases:
        events = asyncio.run(collect(case["question"]))
        parsed = next(e["details"]["parsed"] for e in events if e.get("id") == "route" and e["state"] == "done")
        assert set(parsed["borrowers"]) == set(case["expected"]), case["qid"]
    assert mock.await_count == len(predictions) == 4
    q = cases[1]["question"]
    local = asyncio.run(collect(q, mode="local"))
    refined = asyncio.run(collect(q))[-1]["result"]["options"]
    assert len(local[-1]["result"]["options"]) == 16 and len(refined) == 2
    for query, kwargs in ((q, {"document": local[-1]["result"]["options"][0]["doc_id"]}),
                          ("四川长虹2024年10月9日披露的公告中，长虹网络的借款由谁担保？", {}),
                          (q, {"corpus": "contracts"})):
        asyncio.run(collect(query, **kwargs))
    assert mock.await_count == 5
    for variable in ("MISTRAL_BASE_URL", "MISTRAL_API_KEY", "GUARANTEE_SUBJECT_ENABLED"):
        with monkeypatch.context() as m:
            m.setenv(variable, "0" if variable.endswith("ENABLED") else "")
            offline = asyncio.run(collect(q))
            assert offline[-1]["result"]["options"] == local[-1]["result"]["options"]
    assert mock.await_count == 5
    mock.side_effect = RuntimeError("endpoint unavailable")
    failed = asyncio.run(collect(q))
    assert failed[-1]["result"]["options"] == local[-1]["result"]["options"]
    assert "调用失败" in failed[1]["details"]["parsed"]["subject_method"]
