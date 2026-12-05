"""Interactive retrieval uses corpus text, observable tool decisions and real citation spans."""

import asyncio
import json
from pathlib import Path
from threading import Event

import numpy as np
import pytest

from finrolerag.workbench import engine, reader, retrieval

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def library(tmp_path_factory):
    return retrieval.Library(ROOT / "data", tmp_path_factory.mktemp("vector-cache"))


def execute(lib, q, **kwargs):
    async def collect():
        return [event async for event in engine.run(lib, q, **kwargs)]

    return asyncio.run(collect())


@pytest.mark.parametrize(
    ("question", "corpus", "expected"),
    [
        (
            "浪莎股份2018年10月11日披露的质押公告中，质权银行是哪家，涉及多少股？",
            "filings",
            ("9000000股", "中国进出口银行浙江省分行"),
        ),
        (
            "2018/9/18中电兴发回购股数和支付总金额是多少？",
            "filings",
            ("12454745股", "90027336.01元"),
        ),
        (
            "丁公司委托中行银行向庚公司发放贷款，条款如何描述三方关系？",
            "contracts",
            ("中行银行", "庚公司"),
        ),
        (
            "Who guarantees DEF Company under the agreement with XYZ Bank?",
            "contracts",
            ("ABC Corp", "XYZ Bank"),
        ),
    ],
)
def test_live_query_and_citation(library, monkeypatch, question, corpus, expected):
    def unexpected(*args, **kwargs):
        pytest.fail("offline mode called a provider")

    monkeypatch.setattr(retrieval, "get_embeddings_batch", unexpected)
    monkeypatch.setattr(retrieval, "siliconflow_rerank", unexpected)
    monkeypatch.setattr(reader, "call_llm_with_retry", unexpected)
    events = execute(library, question)
    completed = [e["id"] for e in events if e.get("state") == "done"]
    assert completed == ["route", "scope", "recall", "merge", "answer"]
    r = events[-1]["result"]
    assert r["corpus"] == corpus and r["method"] == "原文摘录"
    assert len({s["chunk_id"] for s in r["sources"]}) == len(r["sources"]) == 5
    p = r["paragraphs"][0]
    assert all(text in p["text"] for text in expected)
    cite = p["citations"][0]
    source = next(s for s in r["sources"] if s["ref"] == cite["ref"])
    parts = library.books[corpus].document(source["chunk_id"])["parts"]
    assert cite["quote"] in next(x["text"] for x in parts if x["chunk_id"] == source["chunk_id"])


def test_agent_clarifies_and_uses_selected_document_or_followup(library):
    q = "浪莎股份的质权银行是哪家，涉及多少股？"
    orig = execute(library, q)[-1]["result"]
    assert orig["status"] == "clarify" and len(orig["options"]) > 1 and not orig["sources"]
    option = next(
        o for o in orig["options"] if o["date"] == "2018-10-11" and "解除" not in o["label"]
    )
    for args in [(q, {"document": option["doc_id"]}), ("2018年10月11日那份", {"previous": q})]:
        r = execute(library, args[0], **args[1])[-1]["result"]
        assert "9000000股" in r["paragraphs"][0]["text"]
        assert {s["doc_id"] for s in r["sources"] if s["channel"] == "A"} == {option["doc_id"]}
    missing = execute(library, "浪莎股份2025年10月11日的质押情况？")[-1]["result"]
    assert (
        missing["status"] == "insufficient" and not missing["sources"] and not missing["paragraphs"]
    )
    changed = execute(
        library, "2018年11月9日那份", previous=q + "（2018-10-11）", document=option["doc_id"]
    )[-1]["result"]
    assert changed["status"] == "completed"
    assert {s["date"] for s in changed["sources"] if s["channel"] == "A"} == {"2018-11-09"}
    assert not execute(library, "火星天气", corpus="contracts")[-1]["result"]["paragraphs"]


def test_contract_partial_party_matches_are_visible_but_do_not_answer(library):
    result = execute(library, "Zebra Bank 向丁公司发放贷款的保证人是谁？")[-1]["result"]
    assert result["status"] == "insufficient" and result["sources"]
    assert not result["paragraphs"] and "部分主体" in result["notice"]


def test_cancelled_query_shares_unfinished_index_build(tmp_path, monkeypatch):
    book = retrieval.Corpus("filings", ROOT / "data/real_finann_bench/chunks.json", tmp_path)
    started, release = Event(), Event()
    builds = []

    def build(texts, *args):
        builds.append(len(texts))
        started.set()
        assert release.wait(5)
        return np.ones((len(texts), 2), dtype=np.float32)

    monkeypatch.setattr(retrieval, "cached_embeddings", build)
    monkeypatch.setattr(retrieval, "get_embeddings_batch", lambda texts: [[1, 1] for _ in texts])

    async def run_queries():
        first = asyncio.create_task(asyncio.to_thread(book.query_vector, "首次查询"))
        assert await asyncio.to_thread(started.wait, 5)
        first.cancel()
        with pytest.raises(asyncio.CancelledError):
            await first
        second = asyncio.create_task(asyncio.to_thread(book.query_vector, "重新查询"))
        release.set()
        assert np.isclose(np.linalg.norm(await second), 1)

    asyncio.run(run_queries())
    assert builds == [len(book.rows)]


def test_model_mode_calls_configured_tools_and_validates_quotes(library, monkeypatch):
    monkeypatch.setattr(
        engine,
        "capabilities",
        lambda: {"embedding": "embed", "reranker": "rank", "reader": "reader"},
    )
    calls = []

    def embed(texts):
        calls.append("embed")
        return [[1.0, 0.25] for _ in texts]

    async def rerank(q, hits, **kwargs):
        calls.append("rank")
        return [{**x, "rerank_score": 0.8, "score": 0.8} for x in hits]

    async def answer(prompt, **kwargs):
        calls.append("read")
        data = json.loads(prompt.split("\n", 1)[1])
        item = next(p for p in data["passages"] if p["eligible"])
        return json.dumps(
            {"claims": [{"text": "回答", "ref": item["ref"], "quote": item["text"][:16]}]}
        )

    monkeypatch.setattr(retrieval, "get_embeddings_batch", embed)
    monkeypatch.setattr(retrieval, "siliconflow_rerank", rerank)
    monkeypatch.setattr(reader, "call_llm_with_retry", answer)
    q = "中电兴发2018年9月18日的回购支付总金额是多少？"
    events = execute(library, q, mode="online")
    r = events[-1]["result"]
    assert {"embed", "rank", "read"} == set(calls)
    assert r["method"] == "reader" and r["paragraphs"][0]["citations"]
    assert any(e.get("summary") == "BM25 + 向量 RRF" for e in events)

    async def bogus(*args, **kwargs):
        return '{"claims":[{"text":"undocumented answer","ref":"E999","quote":"invented"}]}'

    monkeypatch.setattr(reader, "call_llm_with_retry", bogus)
    r = execute(library, q, mode="online")[-1]["result"]
    assert r["method"] == "原文摘录" and "引用" in r["notice"]
    assert all("undocumented" not in p["text"] for p in r["paragraphs"])


def test_browser_api_stream_and_document(tmp_path, monkeypatch):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient
    from finrolerag.workbench import api

    monkeypatch.setattr(
        api, "capabilities", lambda: {"reader": None, "reranker": None, "embedding": None}
    )
    with TestClient(api.create_app(ROOT / "data", tmp_path)) as web:
        assert web.get("/").status_code == web.get("/assets/app.js").status_code == 200
        info = web.get("/api/workspace").json()
        assert info["corpora"]["filings"] == {"documents": 400, "chunks": 1198}
        assert info["corpora"]["contracts"]["chunks"] == 1000
        assert web.post("/api/query", json={"question": "  "}).status_code == 422
        assert web.post("/api/query", json={"question": "q", "mode": "online"}).status_code == 409
        r = web.post("/api/query", json={"question": info["examples"][0]["question"]})
        assert "application/x-ndjson" in r.headers["content-type"]
        result = json.loads(r.text.splitlines()[-1])["result"]
        hit = result["sources"][0]
        doc = web.get(f"/api/sources/filings/{hit['chunk_id']}").json()
        assert doc["doc_id"] == hit["doc_id"]
        assert web.get("/api/sources/contracts/missing").status_code == 404
