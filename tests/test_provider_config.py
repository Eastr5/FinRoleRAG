import asyncio
import os
import runpy
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, Mock

import pytest
import requests

from finrolerag.config.llm import (
    get_embedding_config,
    get_llm_config,
    get_rerank_config,
)
from finrolerag.config.paths import load_env
from finrolerag.llm import client
from finrolerag.query import reranker
from finrolerag.workbench.retrieval import capabilities


@pytest.fixture(autouse=True)
def isolated_credentials(monkeypatch):
    prefixes = ("LLM_", "DEEPSEEK_", "DASHSCOPE_", "SILICONFLOW_", "RERANK_", "EMBEDDING_", "YY_", "MISTRAL_")
    # load_env also sets variables that were previously absent and updates NO_PROXY.
    monkeypatch.setattr(os, "environ", {k: v for k, v in os.environ.items() if not k.startswith(prefixes)})


def test_common_siliconflow_key_works_with_new_and_legacy_templates(tmp_path, monkeypatch):
    template = Path(__file__).resolve().parents[1] / ".env.example"
    config = template.read_text(encoding="utf-8").replace(
        "SILICONFLOW_API_KEY=your_siliconflow_api_key_here", "SILICONFLOW_API_KEY='test-sf'"
    )
    path = tmp_path / ".env"
    path.write_text(config, encoding="utf-8")
    load_env(path)
    for legacy in (False, True):
        if legacy:
            monkeypatch.setenv("EMBEDDING_API_KEY", "your_siliconflow_api_key_here")
            monkeypatch.setenv("RERANK_API_KEY", "your_siliconflow_api_key_here")
        assert get_embedding_config()["api_key"] == get_rerank_config()["api_key"] == "test-sf"
        assert capabilities() == {"reader": None, "embedding": "BAAI/bge-m3", "reranker": "BAAI/bge-reranker-v2-m3"}


def test_keys_follow_their_provider_and_service(monkeypatch):
    monkeypatch.setenv("DASHSCOPE_API_KEY", "test-dash")
    embedding = get_embedding_config()
    assert embedding == {"api_key": "test-dash", "model": "text-embedding-v3",
                         "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1"}
    assert not get_rerank_config()["api_key"]
    monkeypatch.setenv("EMBEDDING_BASE_URL", "https://separate.example/v1/")
    assert not get_embedding_config()["api_key"]
    monkeypatch.delenv("DASHSCOPE_API_KEY")
    monkeypatch.setenv("EMBEDDING_API_KEY", "embedding-only")
    assert get_embedding_config()["api_key"] == "embedding-only"
    assert not get_rerank_config()["api_key"] and not get_llm_config("qwen-plus")["api_key"]

    monkeypatch.setenv("SILICONFLOW_API_KEY", "shared-sf")
    monkeypatch.setenv("RERANK_BASE_URL", "https://another.example/v1")
    assert not get_rerank_config()["api_key"]
    monkeypatch.setenv("RERANK_API_KEY", "rerank-only")
    with pytest.raises(RuntimeError, match="Missing"):
        reranker._call_siliconflow_rerank_sync("q", ["p"], top_n=1, base_url="https://different.example")


def test_placeholders_and_explicit_no_auth_hosts(monkeypatch):
    assert client._is_missing_api_key("your_deepseek_api_key_here", "https://api.deepseek.com")
    monkeypatch.setenv("LLM_NO_AUTH_HOSTS", "chat.internal")
    assert not client._is_missing_api_key("", "http://chat.internal:9000/v1")
    assert client._is_missing_api_key("", "https://other.example/localhost")


@pytest.mark.parametrize("stream", ["0", "1"])
def test_mistral_uses_its_own_credentials_and_structured_output(monkeypatch, stream):
    model = "mistral-small-2603"
    monkeypatch.setenv("LLM_BASE_URL", "https://another.example/v1")
    monkeypatch.setenv("LLM_API_KEY", "generic-only")
    assert get_llm_config(model) == {"model": model, "api_key": "", "base_url": ""}
    monkeypatch.setenv("MISTRAL_API_KEY", "test-mistral")
    monkeypatch.setenv("LLM_STREAM", stream)
    response = MagicMock()
    response.__enter__.return_value = response
    response.json.return_value = {"choices": [{"message": {"content": "ok"}}]}
    response.iter_lines.return_value = ['data: {"choices":[{"delta":{"content":"ok"}}]}']
    post = Mock(return_value=response)
    monkeypatch.setattr(requests, "post", post)
    schema = {"type": "json_object"}
    with pytest.raises(RuntimeError, match="Missing endpoint"):
        asyncio.run(client.call_llm_with_retry("question", preferred_model=model, response_format=schema))
    post.assert_not_called()
    monkeypatch.setenv("MISTRAL_BASE_URL", "https://api.mistral.ai/v1")
    assert asyncio.run(client.call_llm_with_retry("question", preferred_model=model, response_format=schema)) == "ok"
    assert post.call_args.args == ("https://api.mistral.ai/v1/chat/completions",)
    assert post.call_args.kwargs["headers"]["Authorization"] == "Bearer test-mistral"
    assert post.call_args.kwargs["json"]["response_format"] == schema


def test_imported_config_constants_respect_provider_endpoints(monkeypatch):
    monkeypatch.setenv("LLM_BASE_URL", "https://generic.example/v1")
    monkeypatch.setenv("YY_BASE_URL", "https://yy.example/v1")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "deepseek-only")
    monkeypatch.setenv("DASHSCOPE_API_KEY", "dashscope-only")
    path = Path(__file__).resolve().parents[1] / "finrolerag/config/llm.py"
    snapshot = runpy.run_path(str(path))
    assert not snapshot["LLM_API_KEY"]
    assert snapshot["EMBEDDING_API_KEY"] == "dashscope-only" and not snapshot["RERANK_API_KEY"]
    monkeypatch.setenv("LLM_API_KEY", "generic-only")
    assert not runpy.run_path(str(path))["YY_API_KEY"]


def test_quoted_key_and_trailing_slash_are_normalized_for_transport(tmp_path, monkeypatch):
    path = tmp_path / ".env"
    path.write_text('DEEPSEEK_API_KEY="test-key"\nDEEPSEEK_BASE_URL=https://example.test/v1/\n', encoding="utf-8")
    load_env(path)
    response = Mock()
    response.json.return_value = {"choices": [{"message": {"content": "ok"}}]}
    post = Mock(return_value=response)
    monkeypatch.setattr(requests, "post", post)
    assert asyncio.run(client.call_llm_with_retry("q", preferred_model="deepseek-v4-pro")) == "ok"
    assert post.call_args.args == ("https://example.test/v1/chat/completions",)
    assert post.call_args.kwargs["headers"]["Authorization"] == "Bearer test-key"


@pytest.mark.parametrize("transport", [client.call_llm_completion, client.call_llm_stream])
def test_timeout_reads_env_loaded_after_import(transport, tmp_path, monkeypatch):
    response = MagicMock()
    response.__enter__.return_value = response
    response.iter_lines.return_value = ['data: {"choices":[{"delta":{"content":"ok"}}]}']
    response.json.return_value = {"choices": [{"message": {"content": "ok"}}]}
    post = Mock(return_value=response)
    monkeypatch.setattr(requests, "post", post)
    path = tmp_path / ".env"
    path.write_text("LLM_TIMEOUT=300\n", encoding="utf-8")
    for expected in (60, 300):
        if expected == 300:
            load_env(path)
        assert asyncio.run(transport("http://localhost/v1", "", "model", "q")) == "ok"
        assert post.call_args.kwargs["timeout"] == expected
    for blank in ("", "   "):
        monkeypatch.setenv("LLM_TIMEOUT", blank)
        assert asyncio.run(transport("http://localhost/v1", "", "model", "q")) == "ok"
        assert post.call_args.kwargs["timeout"] == 60


@pytest.mark.parametrize("status", [400, 401, 402, 403, 404, 429, 503])
def test_retry_distinguishes_permanent_and_transient_http_errors(monkeypatch, status):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-key")
    rejected = requests.Response()
    rejected.status_code = status
    failure = requests.HTTPError(str(status), response=rejected)
    completion = AsyncMock(side_effect=[failure, "ok"])
    sleep = AsyncMock()
    monkeypatch.setattr(client, "call_llm_completion", completion)
    monkeypatch.setattr(client.asyncio, "sleep", sleep)
    if status in (429, 503):
        assert asyncio.run(client.call_llm_with_retry("q", preferred_model="deepseek-v4-pro")) == "ok"
        assert sleep.await_count == 1 and completion.await_count == 2
    else:
        with pytest.raises(RuntimeError, match=str(status)):
            asyncio.run(client.call_llm_with_retry("q", preferred_model="deepseek-v4-pro"))
        assert sleep.await_count == 0 and completion.await_count == 1
