"""Interactive retrieval uses corpus text, observable tool decisions and real citation spans."""

import asyncio
import json
from pathlib import Path
from threading import Event

import numpy as np
import pytest

from finrolerag.query.filings import vary_question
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


@pytest.mark.parametrize("previous", ["浪莎股份的质权银行是哪家？", "浪莎股份2018年10月11日的质押公告"])
def test_selected_filing_can_switch_event_then_keep_the_new_document(library, previous):
    pledge = "SH600137_2018-10-11_1205490941"
    release = "SH600137_2018-10-11_1205490940"
    switched = execute(
        library, "同一天解除质押的是多少股？", previous=previous, document=pledge
    )[-1]["result"]
    assert switched["corpus"] == "filings"
    assert switched["document"] == release
    assert "12000000股" in switched["paragraphs"][0]["text"]
    continued = execute(
        library, "这份公告的质权银行是哪家？", previous=switched["effective"], document=release
    )[-1]["result"]
    assert continued["document"] == release
    assert {s["doc_id"] for s in continued["sources"] if s["channel"] == "A"} == {release}
    absent = execute(library, "同日回购公告涉及多少股？", previous=previous, document=pledge)[-1]["result"]
    assert absent["status"] == "insufficient" and not absent["paragraphs"]


def test_explicit_event_precedes_document_in_direct_queries(library):
    result = execute(
        library, "浪莎股份2018年10月11日的解除质押公告涉及多少股？",
        document="SH600137_2018-10-11_1205490941",
    )[-1]["result"]
    assert result["document"] == "SH600137_2018-10-11_1205490940"
    assert "12000000股" in result["paragraphs"][0]["text"]


@pytest.mark.parametrize(("title", "expected"), [
    ("股份质押解除公告", {"解除质押"}),
    ("部分股票质押登记解除的公告", {"解除质押"}),
    ("关于股份质押登记的解除", {"解除质押"}),
    ("股东解除部分股份质押的公告", {"解除质押"}),
    ("控股股东部分股份解质押的公告", {"解除质押"}),
    ("部分股份质押及部分股份解除质押的公告", {"质押", "解除质押"}),
    ("股份质押解除及质押的公告", {"质押", "解除质押"}),
    ("大股东股权解押及再质押公告", {"质押", "解除质押"}),
    ("股票质押式回购交易及解除质押的公告", {"质押", "解除质押"}),
    ("解除轮候冻结及股份质押的公告", {"冻结", "质押"}),
    ("解除轮候冻结后再质押的公告", {"冻结", "质押"}),
    ("部分股份解冻、轮候冻结及解除质押的公告", {"冻结", "解除质押"}),
    ("回购公司股份的进展公告", {"回购"}),
])
def test_filing_title_events(title, expected):
    assert retrieval.filing_events(title) == expected


def test_anyang_followup_switches_to_pledge_release(library):
    pledge = "SH600569_2018-09-26_1205464677"
    release = "SH600569_2018-09-11_1205427549"
    result = execute(
        library, "那解除质押那份公告涉及多少股？",
        previous="安阳钢铁的质押公告涉及多少股？", document=pledge,
    )[-1]["result"]
    assert result["status"] == "completed" and result["document"] == release
    paragraph = result["paragraphs"][0]
    assert "290000000股" in paragraph["text"]
    sources = {s["ref"]: s["doc_id"] for s in result["sources"]}
    assert {sources[c["ref"]] for c in paragraph["citations"]} == {release}
    switched_back = execute(
        library, "那质押的公告呢？", previous=result["effective"], document=release,
    )[-1]["result"]
    assert switched_back["status"] == "completed" and switched_back["document"] == pledge


@pytest.mark.parametrize("qid", ["realfinann_pledge_020", "realfinann_pledge_088"])
def test_undated_release_offers_combined_filing(library, qid):
    questions = json.loads((ROOT / "data/real_finann_bench/questions.json").read_text("utf-8"))
    case = next(q for q in questions["questions"] if q["id"] == qid)
    query = vary_question(case, "no_date")["question"]
    result = execute(library, query)[-1]["result"]
    assert result["status"] == "clarify" and not result["paragraphs"]
    options = {o["doc_id"] for o in result["options"]}
    assert len(options) > 1 and case["gold_doc_id"] in options
    selected = execute(library, query, document=case["gold_doc_id"])[-1]["result"]
    assert selected["status"] == "completed" and selected["document"] == case["gold_doc_id"]
    paragraph = selected["paragraphs"][0]
    assert case["gold_fields"]["target_role_entity"] in paragraph["text"]
    assert case["gold_fields"]["target_numeric"] in paragraph["text"]
    sources = {s["ref"]: s for s in selected["sources"]}
    for citation in paragraph["citations"]:
        source = sources[citation["ref"]]
        assert source["chunk_id"] in case["gold_evidence_chunk_ids"]
        assert citation["quote"] in source["text"]


def test_claim_limit_validates_every_displayed_citation(monkeypatch):
    sentences = [f"第{i}条约定了借款人的还款义务。" for i in range(1, 10)]
    sources = [{"ref": "E1", "title": "借款合同", "date": "", "text": "".join(sentences)}]
    claims = [{"text": s, "quote": s, "ref": "E1"} for s in sentences]

    async def answer(*args, **kwargs):
        return json.dumps({"claims": claims})

    monkeypatch.setattr(reader, "call_llm_with_retry", answer)
    paragraphs, method, notice = asyncio.run(reader.compose("还款义务有哪些？", sources, {"E1"}, "model"))
    assert [p["text"] for p in paragraphs] == sentences[:8]
    assert method == "model" and not notice
    claims[7]["quote"] = "不在原文中"
    _, method, notice = asyncio.run(reader.compose("还款义务有哪些？", sources, {"E1"}, "model"))
    assert method == "原文摘录" and "引用" in notice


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
        page = web.get(f"/sources/filings/{hit['chunk_id']}")
        assert page.status_code == 200 and "/assets/source.js" in page.text
        assert web.get("/assets/source.js").status_code == 200
        assert web.get("/sources/contracts/missing").status_code == 404
        assert web.get("/api/sources/contracts/missing").status_code == 404
        assert web.get("/api/sources/contracts/cnli_real_072?document=unrelated").status_code == 404


def test_source_reader_preserves_filing_context_and_cited_span(library):
    book = library.books["filings"]
    doc = book.document("finann_SH600137_2018-10-11_1205490941_c01")
    parts, origin = doc["parts"], doc["origin"]
    full = "".join(s["text"] for s in origin["segments"])
    assert origin["kind"] == "document" and full.startswith(parts[0]["text"])
    assert full.endswith(parts[-1]["text"])
    assert full.count(parts[1]["text"].splitlines()[0]) == 1
    assert [s["text"] for s in origin["segments"] if s["hit"]] == [parts[1]["text"]]
    assert "浪莎控股集团有限公司（以下简称“该公司”）" in full
    assert origin["links"][0]["url"].endswith("/2018-10-11/1205490941.PDF")


def test_benchmark_origin_exposes_only_record_context_and_roles(library, tmp_path):
    from finrolerag.workbench.sources import origin

    book = library.books["contracts"]
    chunk = book.rows[book.by_id["bench_selfbuilt_078"]]
    resolved = book.document(chunk["chunk_id"])["origin"]
    assert resolved["kind"] == "context" and "selfbuilt_banking_006" in resolved["record"]
    assert resolved["segments"] == [{"text": chunk["text"], "hit": True}]
    assert [(r["role"], r["name"]) for r in resolved["roles"]] == [
        ("委托方", "丁公司"),
        ("受托放款银行", "中行银行"),
        ("借款方", "庚公司"),
    ]
    assert "信用风险" not in json.dumps(resolved, ensure_ascii=False)
    assert origin(tmp_path, chunk, [])["kind"] == "excerpt"


def test_external_contracts_show_source_spans_and_ambiguity(library):
    from finrolerag.workbench.sources import origin as resolve_origin

    book = library.books["contracts"]
    doc = book.document("cuad_real_090")
    origin = doc["origin"]
    spans = [s["text"] for s in origin["segments"] if s["hit"]]
    chunk = book.rows[book.by_id["cuad_real_090"]]["text"]
    assert origin["kind"] == "document"
    assert ["".join(s.split()) for s in spans] == [
        "".join(s.split()) for s in chunk.split("<omitted>")
    ]
    assert sum(len(s["text"]) for s in origin["segments"]) > len(chunk)
    row = book.rows[book.by_id["cuad_real_090"]]
    changed = {**row, "metadata": {**row["metadata"], "doc_id": "another_contract"}}
    assert resolve_origin(book.data, changed, [])["kind"] == "excerpt"
    ambiguous = book.document("cnli_real_072")["origin"]
    assert ambiguous["kind"] == "ambiguous" and len(ambiguous["choices"]) == 2
    for choice in ambiguous["choices"]:
        selected = book.document("cnli_real_072", choice["id"])["origin"]
        assert selected["kind"] == "document" and selected["title"] == choice["title"]
        assert selected["selected_document"] == choice["id"]
