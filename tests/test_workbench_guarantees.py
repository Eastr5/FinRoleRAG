"""The 2024 guarantee filings load as an optional third workbench corpus."""

import asyncio
import json
import shutil
from pathlib import Path

import pytest

from finrolerag.workbench import engine, reader, retrieval

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
pytestmark = pytest.mark.skipif(
    not (DATA / "guarantee_2024/chunks.json").is_file(), reason="guarantee corpus not built"
)


@pytest.fixture(scope="module")
def library(tmp_path_factory):
    return retrieval.Library(DATA, tmp_path_factory.mktemp("vector-cache"))


def execute(lib, q, **kwargs):
    async def collect():
        return [event async for event in engine.run(lib, q, **kwargs)]

    return asyncio.run(collect())


def test_benchmark_gold_chunks_exist_in_corpus(library):
    book = library.books["guarantees"]
    assert (len(book.docs), len(book.rows)) == (434, 4167)
    bench = json.loads((DATA / "guarantee_2024/questions.json").read_text(encoding="utf-8"))
    frozen = ROOT / "探索性分析/guarantee_2024/work/guarantee_bench_v1.json"
    assert bench == json.loads(frozen.read_text(encoding="utf-8"))
    assert len(bench) == 184
    gold = {c for q in bench for h in q["hops"] for c in h["gold_chunks"]}
    assert gold <= set(book.by_id)


def test_offline_guarantee_query_cites_the_gold_filing(library, monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("offline mode called a provider")

    monkeypatch.setattr(retrieval, "get_embeddings_batch", unexpected)
    monkeypatch.setattr(retrieval, "siliconflow_rerank", unexpected)
    monkeypatch.setattr(reader, "call_llm_with_retry", unexpected)
    question = "晶科能源2024年6月22日披露的担保进展公告中，为玉环晶科提供的那笔担保，债权人是谁？担保金额是多少？"
    events = execute(library, question)
    assert [e["id"] for e in events if e.get("state") == "done"] == [
        "route", "scope", "recall", "merge", "answer"
    ]
    r = events[-1]["result"]
    assert r["corpus"] == "guarantees" and r["status"] == "completed" and r["method"] == "原文摘录"
    gold = "688223_2024-06-22_1220426271"
    assert gold in {s["doc_id"] for s in r["sources"]}  # channel B may add other filings
    p = r["paragraphs"][0]
    assert "平安银行股份有限公司杭州分行" in p["text"] and "1亿元" in p["text"]
    cited = {c["ref"] for c in p["citations"]}
    assert {s["doc_id"] for s in r["sources"] if s["ref"] in cited} == {gold}
    assert all(s["source_label"] == "担保公告" for s in r["sources"])


@pytest.mark.parametrize(
    ("question", "corpus"),
    [
        # 美年健康 has 2018 pledge filings and 2024 guarantee filings.
        ("美年健康2024年6月15日披露的担保进展公告中，债权人是谁？", "guarantees"),
        ("美年健康2018年的股权质押公告中质权人是谁？", "filings"),
        ("晶科能源2024年6月22日的公告提到了哪家银行？", "guarantees"),
        ("浪莎股份2018年10月11日披露的质押公告中，质权银行是哪家？", "filings"),
        ("丁公司委托中行银行向庚公司发放贷款，条款如何描述三方关系？", "contracts"),
    ],
)
def test_routing_separates_the_two_filing_corpora(library, question, corpus):
    assert library.route(question) == corpus


def test_guarantee_source_page_shows_body_and_highlights_the_chunk(library):
    book = library.books["guarantees"]
    doc = book.document("688223_2024-06-22_1220426271_c01")
    origin = doc["origin"]
    body = "".join(s["text"] for s in origin["segments"])
    assert origin["kind"] == "document" and origin["label"] == "担保公告"
    assert [s["text"] for s in origin["segments"] if s["hit"]] == [doc["parts"][1]["text"]]
    positions = [body.index(p["text"]) for p in doc["parts"]]
    assert positions == sorted(positions)
    assert origin["links"][0]["url"].startswith("http://www.cninfo.com.cn/")


def test_guarantee_corpus_is_optional(tmp_path):
    for sub in ("real_finann_bench/chunks.json", "chunk_corpus_v2/chunks_v2.json"):
        (tmp_path / sub).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(DATA / sub, tmp_path / sub)
    lib = retrieval.Library(tmp_path, tmp_path / "cache")
    assert set(lib.books) == {"filings", "contracts"}
    assert lib.route("晶科能源2024年6月22日的担保公告") in (None, "filings", "contracts")
    name, _, _ = lib.resolve("晶科能源2024年6月22日的担保公告", "guarantees", "")
    assert name is None


def test_api_lists_the_corpus_and_its_examples(tmp_path, monkeypatch):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from finrolerag.workbench import api

    monkeypatch.setattr(
        api, "capabilities", lambda: {"reader": None, "reranker": None, "embedding": None}
    )
    with TestClient(api.create_app(DATA, tmp_path)) as web:
        info = web.get("/api/workspace").json()
        assert info["corpora"]["guarantees"] == {"documents": 434, "chunks": 4167}
        example = next(e for e in info["examples"] if e["corpus"] == "guarantees")
        r = web.post("/api/query", json={"question": example["question"], "corpus": "guarantees"})
        result = json.loads(r.text.splitlines()[-1])["result"]
        assert result["corpus"] == "guarantees" and result["status"] == "completed"
        hit = result["sources"][0]["chunk_id"]
        assert web.get(f"/api/sources/guarantees/{hit}").json()["origin"]["kind"] == "document"
        response = web.post("/api/query", json={"question": "为长虹网络提供的担保有没有反担保？"})
        events = [json.loads(line) for line in response.iter_lines()]
        parsed = next(e["details"]["parsed"] for e in events if e.get("id") == "route" and e["state"] == "done")
        assert parsed["borrowers"] == ["长虹网络"] and len(parsed["stock_codes"]) == 1
        assert parsed["stock_codes"][0].endswith("600839")
        assert len(events[-1]["result"]["options"]) == 2
