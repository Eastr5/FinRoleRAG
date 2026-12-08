"""Regressions against the archived guarantee pilot; only the lexical replay needs full text."""
import asyncio
import json
import shutil
import subprocess
import sys
from pathlib import Path
from unittest.mock import AsyncMock

import numpy as np
import pytest

PILOT = Path(__file__).resolve().parents[1] / "探索性分析" / "guarantee_2024"
WORK = PILOT / "work"
sys.path.insert(0, str(PILOT / "scripts"))
import s15_arch_compare as arch
import s16_bench as bench
from guarantee_amounts import same_amount
from guarantee_names import after_unmatched_close, usable_alias
from guarantee_questions import read_json
from guarantee_scope import BACKGROUND_FIELD, CROSS_FILING, check_issuer_omission, company_aliases, parse_scope, party_of, select_evidence
from guarantee_scoring import event_amount_hits, key_hit, score_answer, score_relations


@pytest.fixture(scope="module")
def questions():
    return {q["qid"]: q for q in read_json(WORK / "guarantee_bench_v1.json")}


@pytest.mark.parametrize(("a", "b", "equal"), [
    ("15,000万元", "15,000万美元", False), ("100万元", "100亿元", False),
    ("壹亿伍仟万元整", "15,000万元", True), ("1亿元", "未说明", False),
    ("1,000（万元）", "人民币一千万元", True), ("未说明", "未披露", True),
    ("10万元、20万美元", "10万元、20万欧元", False),
    ("人民币一万二千万元", "1.2亿元", True), ("壹万伍仟万元", "15,000万元", True),
    ("一亿零三万元", "10003万元", True), ("一万亿元", "10000亿元", True),
])
def test_crosscheck_money(a, b, equal):
    assert same_amount(a, b) is equal


def test_cross_filing_answer_binds_amounts_to_creditors(questions):
    q = questions["V017"]
    pair = "中信银行南昌分行{}；中国银行彭泽支行{}。"
    assert event_amount_hits(q, pair.format("10,000万元", "3亿元")) == (2, 2)
    assert event_amount_hits(q, pair.format("3亿元", "1亿元")) == (0, 2)
    assert event_amount_hits(q, pair.format("1亿美元", "3亿元")) == (1, 2)
    assert event_amount_hits(q, "中信银行南昌分行、中国银行彭泽支行分别为1亿元和3亿元。") == (2, 2)
    assert event_amount_hits(questions["X005"], "中国进出口银行江西省分行，壹亿元（即10,000万元）。") == (1, 2)
    for item in questions.values():
        if item.get("event_amounts"):
            n = len(item["event_amounts"])
            assert event_amount_hits(item, item["answer"]) == (n, n), item["qid"]


def test_qualified_legal_names_and_unstated_creditor(questions):
    name = "Sungrow Power (Hong Kong) Co., Limited"
    assert after_unmatched_close("）" + name) == name and not usable_alias("CO., LIMITED")
    q = questions["V038"]
    row = {"担保方": name, "被担保方": "智利阳光", "债权人": "未说明"}
    assert score_answer(q, q["answer"], [row])["ok"]
    for wrong in ("Other Power (Hong Kong) Co., Limited", "CO., LIMITED"):
        role = score_relations(q["gold_relations"], [{**row, "担保方": wrong}])
        assert role["field_correct"] < role["field_total"]
    g = questions["G04"]
    row = {"担保方": "零八一电子集团有限公司", "被担保方": "零八一电子集团四川天源机械有限公司",
           "债权人": "中国银行股份有限公司广元分行", "反担保方": "无"}
    assert score_answer(g, "零八一电子集团有限公司提供保证，本金最高1,000万元。", [row])["ok"]
    assert not score_answer(g, g["answer"], [{**row, "债权人": "未说明"}])["ok"]
    shared = questions["B008"]
    assert key_hit("中持绿色单独担保3,000万元，债权人宁波银行。", shared["key_points"])[0] < len(shared["key_points"])
    assert key_hit(shared["answer"], shared["key_points"])[0] == len(shared["key_points"])


def test_template_evidence_is_from_its_source_filing(questions):
    for q in questions.values():
        if q.get("source_events"):
            by_filing = {e["doc_id"]: e["date"] for e in q["source_events"]}
            assert set(q["gold_docs"]) == set(by_filing), q["qid"]
            for hop in q["hops"]:
                assert {by_filing[c.rsplit("_c", 1)[0]] for c in hop["gold_chunks"]} == {hop["doc_date"]}
    q = questions["C031"]
    assert len(q["source_events"]) == 3
    by_event = [(h["event"], [c.rsplit("_", 1)[1] for c in h["gold_chunks"]]) for h in q["hops"]]
    assert by_event == [("e724", ["c10"]), ("e725", ["c02", "c13"]), ("e711", ["c01"]), ("e711", ["c07"])]
    rels = [{f: names[0] for f, names in row.items()} for row in q["gold_relations"]]
    assert score_answer(q, q["answer"], rels)["ok"]
    for wrong in (q["answer"].replace("30,000", "150,000"), q["answer"].replace("12,000", "24,000"),
                  q["answer"].replace("中行金坛支行", "建行金坛支行")):
        assert not score_answer(q, wrong, rels)["ok"]


def test_scope_and_paragraph_selection(questions):
    for k, name in {"M11": "长虹网络", "G04": "零八一天源", "G05": "佳华信产", "M07": "仙居种猪"}.items():
        assert party_of(questions[k]["question"]) == name
    assert party_of("谁为欣与盛公司向银行采购提供担保？", ["欣与盛公司"]) == "欣与盛公司"
    filings = read_json(WORK / "doc_meta.json")
    aliases = company_aliases(read_json(WORK / "alias_table.json"))
    companies = {d["company"]: d["code"] for d in filings}
    assert parse_scope({"question": "谁为长虹网络在中行的贷款提供担保？"}, filings, companies, aliases)[0] == "600839"
    ambiguous = {"长虹网络": {"111111", "222222"}}
    assert parse_scope({"question": "谁为长虹网络提供担保？"}, filings, companies, ambiguous) == (None, None)
    for date in ("2024年10月9日", "2024-10-09"):
        assert parse_scope({"question": f"四川长虹{date}披露的公告"}, filings, companies)[1] == {"2024-10-09"}
    assert parse_scope({"question": "四川长虹2024年10月9日为长虹网络提供担保"}, filings, companies)[1] is None
    chunks = [{"doc_id": d} for d in ("a", "a", "b", "c")]
    ranks = list(enumerate((1.0, 0.9, 0.8, 0.7)))
    assert select_evidence(ranks, chunks, 3, False) == [0, 1, 2]
    assert select_evidence(ranks, chunks, 3, True) == [0, 2, 3]
    counts = check_issuer_omission(questions.values(), filings, read_json(WORK / "alias_table.json"))
    assert counts["公司名"]["未锁定"] == 138
    assert counts["公司名及公告别名"]["正确"] > counts["公司名"]["正确"]
    assert counts["公司名及公告别名"]["错误"] == 0


def test_disclosure_scope_and_cross_filing_routing(questions):
    docs = read_json(WORK / "doc_meta.json")
    companies = {d["company"]: d["code"] for d in docs}
    for date in ("2019年5月1日披露", "2019年2月", "2019年2月至5月"):
        assert parse_scope({"question": f"四川长虹{date}的公告"}, docs, companies) == ("600839", None)
    paired = {"question": "东方日升2024年4月12日和11月7日披露的公告"}
    assert parse_scope(paired, docs, companies) == ("300118", {"2024-04-12", "2024-11-07"})
    mixed = {"question": "四川长虹2024年10月9日披露的公告中，11月2日是签约日吗？"}
    assert parse_scope(mixed, docs, companies) == ("600839", {"2024-10-09"})
    assert CROSS_FILING.search("2024年甲公司担保的项目分别涉及哪些银行？")
    assert CROSS_FILING.search("甲公司全年一共收回了多少代偿款？")
    assert CROSS_FILING.search("2024年这些保证合同分别为哪些子公司增信？")
    assert CROSS_FILING.search("乙公司代偿之后，双方在交易中的身份怎样变化？")
    assert not CROSS_FILING.search("2024年3月27日披露的公告中，两笔担保金额合计多少？")
    for q in questions.values():
        _, dates = parse_scope(q, docs, companies)
        across = bool(CROSS_FILING.search(q["question"]) or
                      (dates and len(dates) == 1 and BACKGROUND_FIELD.search(q["question"])))
        assert across == (len(q["gold_docs"]) > 1), q["qid"]


def test_offline_report_without_chunks_or_saved_scores(tmp_path):
    work = tmp_path / "work"
    work.mkdir()
    page = tmp_path / "H_architecture.html"
    old_page = (PILOT / page.name).read_text(encoding="utf8")
    start, end = "<!-- frozen-scores -->", "<!-- /frozen-scores -->"
    page.write_text(old_page.split(start)[0] + start + "stale" + end + old_page.split(end)[1], encoding="utf8")
    for file in ("guarantee_bench_v1.json", "arch_retrieval.json", "arch_chunk_index.json"):
        shutil.copyfile(WORK / file, work / file)
    filename = "arch_answers_claude-haiku-5-5.json"
    rows = [{k: r[k] for k in ("qid", "variant", "rep", "answer", "relations")} for r in read_json(WORK / filename)]
    (work / filename).write_text(json.dumps(rows, ensure_ascii=False), encoding="utf8")
    subprocess.run([sys.executable, "-S", "-X", "utf8", str(PILOT / "scripts/s16_bench.py"), str(work), "report"],
                   cwd=tmp_path, capture_output=True, check=True)
    assert (work / "bench_report.md").read_bytes() == (WORK / "bench_report.md").read_bytes()
    assert page.read_text(encoding="utf8") == old_page
    with pytest.raises(ValueError, match="duplicate"):
        bench.rescore([{"qid": "M11"}], {}, [rows[0], rows[0]])


def test_input_changes_invalidate_retrieval_and_reader_caches(tmp_path, monkeypatch):
    chunks = [{"chunk_id": "a_c00", "doc_id": "a", "code": "1", "company": "甲公司", "date": "2024-09-05",
               "text": "a", "text_with_header": "a"}]
    assert arch.retrieval_key(chunks, {}) != arch.retrieval_key([{**chunks[0], "text": "b"}], {})
    assert arch.retrieval_key(chunks, {}) != arch.retrieval_key(chunks, {"by_company": {}})
    assert arch.retrieval_key(chunks, {}, bm25=True) != arch.retrieval_key(chunks, {})
    monkeypatch.setattr(arch, "cached_embeddings", lambda *args: np.array([[1.0]]))
    monkeypatch.setattr(arch, "get_embeddings_batch", lambda texts: [[1.0] for _ in texts])
    seen = []

    def retrieve(q, *unused):
        seen.append(q["question"])
        return {"A_base": [0]}, {"code": "1"}

    monkeypatch.setattr(arch, "retrieve", retrieve)
    q = {"qid": "Q", "type": "单公告", "question": "原问", "key_points": [["回答"]]}
    for wording in ("原问", "原问", "改写"):
        arch.retrieve_questions([{**q, "question": wording}], chunks, {}, tmp_path, tmp_path / "run")
    assert seen == ["原问", "改写"]
    reader = AsyncMock(return_value='{"answer":"回答","relations":[]}')
    monkeypatch.setattr("finrolerag.llm.client.call_llm_with_retry", reader)
    hits = {"Q": {"A_base": ["a_c00"], "D_scope": ["a_c00"]}}
    for settings in ("effort-medium", "effort-medium", "effort-high"):
        rows = asyncio.run(arch.answer_all([q], hits, {"a_c00": chunks[0]}, 1, list(hits["Q"]),
                                           "model", tmp_path / "resume.jsonl", settings))
        assert len(rows) == 2 and all(r["ok"] for r in rows)
    assert reader.await_count == 2


def test_bm25_run_works_without_model_services(tmp_path, monkeypatch):
    def unavailable(*args):
        pytest.fail("BM25 replay called a model service")

    monkeypatch.setattr(arch, "cached_embeddings", unavailable)
    monkeypatch.setattr(arch, "get_embeddings_batch", unavailable)
    monkeypatch.setattr(arch, "rerank", unavailable)
    chunks = [{"chunk_id": "filing_c00", "doc_id": "filing", "code": "1", "company": "甲公司",
               "date": "2024-05-03", "text": "甲公司提供担保", "text_with_header": "甲公司提供担保"}]
    q = {"qid": "Q", "question": "甲公司2024年5月3日披露的担保公告"}
    run = tmp_path / arch.retrieval_key(chunks, {}, bm25=True)
    retrieved, _ = arch.retrieve_questions([q], chunks, {}, tmp_path, run, bm25=True)
    assert retrieved["Q"]["H_party_cov"] == ["filing_c00"]
    assert read_json(run / "arch_retrieval.json")["retrieved"] == retrieved


@pytest.mark.skipif(not (WORK / "chunks.json").exists(), reason="requires the reconstructed guarantee corpus")
def test_full_corpus_lexical_replay(questions):
    chunks = read_json(WORK / "chunks.json")
    texts = [c["text_with_header"] for c in chunks]
    index = arch.SimpleHybridIndex(texts, None)
    table = read_json(WORK / "alias_table.json")
    companies = {c["company"]: c["code"] for c in chunks}
    aliases = company_aliases(table)

    def replay(q):
        got, _ = arch.retrieve(q, None, index, chunks, texts, companies, aliases, table["by_filing"], arch.lexical_order)
        return {v: [chunks[i]["chunk_id"] for i in ids] for v, ids in got.items()}

    for k in ("M11", "G07", "G08", "G09", "G11", "G17"):
        q = questions[k]
        got = replay(q)
        h, dual = got["H_party_cov"], got["I_party_dual"]
        assert len(h) <= 8 and len(dual) <= 8 and len(set(dual)) == len(dual)
        assert all(arch.hop_hits(q, dual))
        if k == "M11":
            assert h[0] in q["hops"][0]["gold_chunks"] and h == dual
        elif k in ("G11", "G17"):
            assert arch.hop_hits(q, h) == [True, False]
            assert dual[:len(h[:6])] == h[:6]
        else:
            assert all(arch.hop_hits(q, h))
    for when in ("2019年5月1日披露", "2019年2月"):
        got = replay({"question": f"四川长虹{when}的担保公告涉及谁？"})
        for v in ("D_scope", "E_scope_cov", "H_party_cov", "I_party_dual"):
            assert got[v] and all(cid.startswith("600839_") for cid in got[v])
