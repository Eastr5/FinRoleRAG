"""Regression checks for financial fields, cache identity and final retrieval paths."""

import asyncio
import json
from pathlib import Path
from unittest.mock import AsyncMock

import numpy as np
import pytest

from finrolerag.eval.fed_retrieval import update_fed_metrics
from finrolerag.eval.finann import match_quantity, role_status
from finrolerag.pipeline.postprocess import post_process_answer
from finrolerag.query.filings import VARIANTS, FilingCatalog, query_date, vary_question
from scripts import run_real_finann_bench as run

ROOT = Path(__file__).resolve().parents[1]


def load_data(name):
    return json.loads((ROOT / "data/real_finann_bench" / f"{name}.json").read_text(encoding="utf-8"))[name]


def test_all_official_answers_survive_postprocessing_and_field_scoring():
    for q in load_data("questions"):
        pred = post_process_answer(q["answer"], "unrelated reference")
        assert pred == q["answer"]
        fields = q["gold_fields"]
        assert match_quantity(pred, fields["target_numeric"], "股"), q["id"]
        if "target_amount" in fields:
            assert match_quantity(pred, fields["target_amount"], "元"), q["id"]
        if fields["target_role_entity"]:
            assert role_status(pred, q["category"], fields["target_role_entity"], "") == "confirmed", q["id"]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("数量为3.2万股，支付1亿元。", True),
        ("股份数，32,000股。", True),
        ("支付32,000元。", False),
        ("-32000股", False),
        ("32001股", False),
        ("甲32000股，乙31000股", False),
        ("每股价格为32000元", False),
    ],
)
def test_share_matching(text, expected):
    assert match_quantity(text, "32000股", "股") is expected
    assert post_process_answer("-32000股") == "-32000股"


def test_amount_is_independent_of_shares_price_and_year():
    assert match_quantity("回购2万股，支付了1.23亿元。", "123000000.00元", "元")
    assert not match_quantity("回购123000000股。", "123000000元", "元")
    assert not match_quantity("年份为2018，成交价为2018元/股。", "2018元", "元")


def test_explicit_role_assignments_direction_and_unknown():
    target = "甲方银行"
    category = "pledge_ask_pledgee"
    assert role_status("乙方向甲方银行质押100股。", category, target, "") == "confirmed"
    assert role_status("甲方银行是出质人，质权人是乙方银行。", category, target, "") == "contradicted"
    assert role_status("甲方银行向乙方银行质押100股。", category, target, "") == "contradicted"
    assert role_status("本次质权人不是甲方银行。", category, target, "") == "contradicted"
    assert role_status("提到甲方银行和乙方银行。", category, target, "") == "unresolved"
    assert role_status("质权人是乙方银行，甲方银行。", category, target, "") == "unresolved"
    assert role_status("乙方向甲方银行借款。", category, target, "") == "unresolved"


def test_query_variants_keep_labels_out_of_retriever_and_issuer_lookup():
    q = load_data("questions")[0]
    catalog = FilingCatalog(load_data("chunks"))
    assert catalog.parse("600277股票最近披露的公告")["stock_codes"] == ["SH600277"]
    assert catalog.parse("请查看600277.SH的公告")["stock_codes"] == ["SH600277"]
    assert catalog.parse("担保涉及600277股")["stock_codes"] == []
    assert catalog.parse("SZ600277的公告")["stock_codes"] == []
    for variant in VARIANTS:
        v = vary_question(q, variant)
        changed = {
            **q,
            "gold_fields": {**q["gold_fields"], "target_role_entity": "hidden", "target_numeric": "777777股"},
        }
        assert vary_question(changed, variant)["question"] == v["question"]
        parsed = catalog.parse(v["question"])
        assert q["gold_fields"]["stock_code"] in parsed["stock_codes"]
        assert parsed["date"] == (None if variant == "no_date" else q["gold_fields"]["announce_date"])
    assert query_date("2018/02/30披露的公告") is None
    assert query_date("比较2018年1月2日和2018-01-03的披露") is None


def test_contract_metrics_score_the_final_five():
    records = {"dual": [{"id": "q", "gold_chunk_id": "gold", "fed_chunk_ids": ["a", "b", "c", "d", "e"]}]}
    overall = {"count": 1, "scoped_channel_a": {"recall@5": 1}}
    subset = dict(overall)
    update_fed_metrics(overall, subset, records, {"q"})
    assert overall["dual"]["recall@5"] == subset["dual"]["recall@5"] == 0
    assert overall["scoped_channel_a"]["recall@5"] == 1


def test_embedding_cache_uses_input_order_model_and_rejects_zero_vectors(tmp_path, monkeypatch):
    model = {"base_url": "test", "model": "model-1"}
    monkeypatch.setattr(run, "get_embedding_config", lambda: model)
    batches = []

    def embed(texts):
        batches.append(texts)
        return [[1.0, 0.0] if t == "a" else [0.0, 1.0] for t in texts]

    monkeypatch.setattr(run, "get_embeddings_batch", embed)
    path = tmp_path / "vectors.npy"
    assert np.array_equal(run.load_or_compute_embeddings(["a", "b"], path, "test"), np.eye(2))
    run.load_or_compute_embeddings(["a", "b"], path, "test")
    assert len(batches) == 1
    assert np.array_equal(run.load_or_compute_embeddings(["b", "a"], path, "test"), np.eye(2)[::-1])
    model["model"] = "model-2"
    run.load_or_compute_embeddings(["a", "b"], path, "test")
    assert len(batches) == 3
    monkeypatch.setattr(run, "get_embeddings_batch", lambda ts: [[0.0, 0.0]] * len(ts))
    with pytest.raises(ValueError, match="zero embeddings"):
        run.load_or_compute_embeddings(["unavailable"], path, "test")


def test_reader_reuses_only_matching_raw_answers(tmp_path, monkeypatch):
    q = load_data("questions")[0]
    m = run.METHODS[0]
    hits = {q["id"]: {m: [{"idx": 0, "chunk_id": "chunk"}]}}
    path = tmp_path / "rows.json"
    path.write_text(json.dumps([{"id": q["id"], "prediction": "legacy"}]), encoding="utf-8")
    reader = AsyncMock(return_value="Answer: 9000000股。支付1000元。")
    monkeypatch.setattr(run, "call_llm_with_retry", reader)

    def generate(question=q, model="test", body="text"):
        return asyncio.run(run.run_llm_for_method(m, [question], hits, [body], [], model, 1, path))[0]

    first = generate()
    assert first["raw_prediction"].startswith("Answer:")
    assert first["prediction"] == "9000000股。支付1000元。"
    assert generate() == first and reader.await_count == 1
    generate(model="different")
    generate(model="different", question={**q, "question": "changed"})
    generate(model="different", question={**q, "question": "changed"}, body="different evidence")
    monkeypatch.setattr(run, "STANDARD_PROMPT", "{question} / {retrieved_context}")
    generate(model="different", question={**q, "question": "changed"}, body="different evidence")
    assert reader.await_count == 5


def test_retrieval_cache_invalidates_changed_question_at_same_size(tmp_path, monkeypatch):
    chunks = load_data("chunks")[:3]
    texts = [c["text"] for c in chunks]
    embeddings = np.eye(len(chunks), dtype=np.float32)
    qs = [{"id": "q", "question": "哪一份公告？"}]
    calls = []

    def rerank(query, indices, bodies, top_n):
        calls.append(query)
        return [(i, 0.5) for i in indices[:top_n]]

    monkeypatch.setattr(run, "rerank_candidates", rerank)

    def retrieve():
        return run.retrieve_all_methods(
            chunks,
            texts,
            texts,
            embeddings,
            embeddings,
            qs,
            embeddings[:1],
            tmp_path / "cache.json",
            workers=1,
        )

    before = retrieve()
    assert before == retrieve() and len(calls) == 2
    qs[0]["question"] = "另一问"
    retrieve()
    assert calls[-2:] == ["另一问", "另一问"]


def test_phase6_cli_runs_all_three_methods_and_resumes_in_isolation(tmp_path, monkeypatch):
    import sys

    q = load_data("questions")[0]
    chunks = [c for c in load_data("chunks") if c["doc_id"] == q["gold_doc_id"]]
    bench = tmp_path / "bench"
    bench.mkdir()
    (bench / "questions.json").write_text(json.dumps({"questions": [q]}), encoding="utf-8")
    (bench / "chunks.json").write_text(json.dumps({"chunks": chunks}), encoding="utf-8")
    monkeypatch.setattr(run, "BENCH_DIR", bench)
    monkeypatch.setattr(run, "get_embeddings_batch", lambda texts: [[1.0, 0.25] for _ in texts])
    reranks = []

    def rerank(query, indices, texts, top_n):
        reranks.append(query)
        return [(i, 0.75) for i in indices[:top_n]]

    monkeypatch.setattr(run, "rerank_candidates", rerank)
    llm = AsyncMock(return_value=q["answer"])
    monkeypatch.setattr(run, "call_llm_with_retry", llm)
    argv = [
        "run",
        "--output-dir",
        str(tmp_path / "out"),
        "--query-variant",
        "stock_code",
        "--rerank-workers",
        "1",
    ]
    monkeypatch.setattr(sys, "argv", [*argv, "--retrieval-only"])
    run.main()
    file = next((tmp_path / "out" / "stock_code").glob("*/retrieval_eval.json"))
    assert set(json.loads(file.read_text(encoding="utf-8"))) == set(run.METHODS)
    assert llm.await_count == 0 and len(reranks) == 3
    monkeypatch.setattr(sys, "argv", argv)
    run.main()
    assert llm.await_count == 3 and len(reranks) == 3
    assert all(call.kwargs["allow_fallback"] is False for call in llm.await_args_list)
    folder = file.parent
    assert json.loads((folder / "field_eval.json").read_text(encoding="utf-8"))[
        "raw_predictions_available"
    ] == dict.fromkeys(run.METHODS, 1)
    for method in run.METHODS:
        rows = json.loads((folder / f"results_{method}.json").read_text(encoding="utf-8"))
        assert rows[0]["raw_prediction"] == rows[0]["prediction"] == q["answer"]
        assert rows[0]["id"].endswith("__stock_code")
    run.main()
    assert llm.await_count == 3 and len(reranks) == 3


def test_contract_run_scores_saved_context_and_preserves_reader_output(tmp_path, monkeypatch):
    from argparse import Namespace

    from scripts import run_in_corpus_bench as contracts

    folder = tmp_path / "data" / "chunk_corpus_v2"
    folder.mkdir(parents=True)
    corpus = json.loads((ROOT / "data/chunk_corpus_v2/chunks_v2.json").read_text(encoding="utf-8"))["chunks"][
        :30
    ]
    (folder / "chunks_v2.json").write_text(json.dumps({"chunks": corpus}), encoding="utf-8")
    np.save(folder / "chunks_v2_embeddings.npy", np.ones((len(corpus), 2), dtype=np.float32))
    q = contracts.load_all_datasets(str(ROOT / "data/mini_finrole_eval_cleaned"), include_omnieval=True)[0]
    monkeypatch.setattr(contracts, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(contracts, "code_fingerprint", lambda *paths: "fixture")
    monkeypatch.setattr(contracts, "load_all_datasets", lambda *args, **kwargs: [q])
    monkeypatch.setattr(contracts, "get_embeddings_batch", lambda *args, **kwargs: [[1.0, 1.0]])

    async def rerank(question, candidates, top_k, **kwargs):
        return [{**c, "rerank_score": 0.5} for c in candidates[:top_k]]

    monkeypatch.setattr(contracts, "siliconflow_rerank", rerank)
    llm = AsyncMock(return_value="Answer: The bank received 9000000 shares.")
    monkeypatch.setattr(contracts, "call_llm_with_retry", llm)
    args = Namespace(
        data_dir="test",
        output_dir=tmp_path / "out",
        max_questions=None,
        refresh_cache=False,
        concurrency=1,
        resume=True,
        model="test",
    )
    asyncio.run(contracts.run_benchmark(args))
    folder = next((tmp_path / "out").iterdir())
    result = json.loads((folder / "entity_scoped_comparison.json").read_text(encoding="utf-8"))
    for method in ("standard_hybrid_rerank", "entity_scoped_hybrid_rerank"):
        row = json.loads((folder / f"results_{method}.json").read_text(encoding="utf-8"))["results"][0]
        assert row["raw_prediction"] == llm.return_value
        assert result["retrieval_all"][method]["recall@5"] == int(
            row["gold_chunk_id"] in row["fed_chunk_ids"]
        )
    asyncio.run(contracts.run_benchmark(args))
    assert llm.await_count == 2


def test_embedding_memory_cache_is_scoped_to_service(monkeypatch):
    from types import SimpleNamespace

    from finrolerag.eval import semantic

    config = {"base_url": "service-a", "model": "same-name"}
    calls = []

    def create(*, model, input):
        calls.append(config["base_url"])
        vector = [1.0, 0.0] if config["base_url"] == "service-a" else [0.0, 1.0]
        return SimpleNamespace(data=[SimpleNamespace(index=0, embedding=vector)])

    monkeypatch.setattr(semantic, "_EMBEDDING_CACHE", {})
    monkeypatch.setattr(semantic, "get_embedding_config", lambda: config)
    monkeypatch.setattr(
        semantic, "_get_embedding_client", lambda: SimpleNamespace(embeddings=SimpleNamespace(create=create))
    )
    assert semantic.get_embedding("x") == semantic.get_embeddings_batch(["x"])[0] == [1.0, 0.0]
    config["base_url"] = "service-b"
    assert semantic.get_embeddings_batch(["x"]) == [[0.0, 1.0]]
    assert calls == ["service-a", "service-b"]
