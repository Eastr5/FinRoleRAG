"""Offline unit tests for Chunk Corpus v2, Hybrid BM25+Vector RRF, and Cross-Encoder Rerank.

Zero network / API calls required: mocks SiliconFlow `/rerank` and LLM responses.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]


class TestChunkCorpusV2Schema:
    def test_chunks_v2_integrity_and_no_leakage(self):
        chunks_path = PROJECT_ROOT / "data" / "chunk_corpus_v2" / "chunks_v2.json"
        assert chunks_path.exists(), "data/chunk_corpus_v2/chunks_v2.json missing"

        payload = json.loads(chunks_path.read_text(encoding="utf-8"))
        chunks = payload["chunks"]
        assert payload["schema_version"] == "chunk_corpus_v2"
        assert len(chunks) == 1000

        seen_ids: set[str] = set()
        covered_qids: set[str] = set()
        required_meta_keys = {
            "corpus_tier", "doc_source", "doc_id", "domain", "language",
            "clause_type", "section_path", "effective_date", "parties_mentioned",
        }
        forbidden_keys = {"hidden_labels", "role_direction", "role_sensitive", "right_obligation"}

        for c in chunks:
            cid = c["chunk_id"]
            assert cid not in seen_ids, f"Duplicate chunk_id: {cid}"
            seen_ids.add(cid)
            assert c["text"].strip()
            meta = c["metadata"]
            assert required_meta_keys.issubset(meta.keys())
            assert not (forbidden_keys & set(c.keys()))
            assert not (forbidden_keys & set(meta.keys()))
            assert meta["language"] in ("zh", "en")
            covered_qids.update(c.get("source_question_ids", []))

        # Verify all 475 cleaned benchmark questions have exclusion mappings
        cleaned_dir = PROJECT_ROOT / "data" / "mini_finrole_eval_cleaned"
        cleaned_qids: set[str] = set()
        for fp in sorted(cleaned_dir.glob("*.json")):
            data = json.loads(fp.read_text(encoding="utf-8"))
            qs = data.get("questions", data) if isinstance(data, dict) else data
            for q in qs:
                cleaned_qids.add(q["id"])
        assert len(cleaned_qids) == 475
        assert cleaned_qids.issubset(covered_qids)


class TestHybridChunkStore:
    def _make_sample_store(self):
        from finrolerag.query.hybrid_store import HybridChunkStore

        chunks = [
            {
                "chunk_id": "zh_g1",
                "text": "担保协议: A公司为B公司向中信银行的5000万元贷款提供连带责任保证。",
                "source_question_ids": ["q_zh_1"],
                "metadata": {
                    "doc_source": "fr2kg",
                    "domain": "guarantee",
                    "language": "zh",
                    "clause_type": "guarantee_clause",
                    "parties_mentioned": ["A公司", "B公司", "中信银行"],
                },
            },
            {
                "chunk_id": "zh_g2",
                "text": "质押合同: 丙公司以其持有的股权向招商银行提供质押担保。",
                "source_question_ids": ["q_zh_2"],
                "metadata": {
                    "doc_source": "fr2kg",
                    "domain": "pledge",
                    "language": "zh",
                    "clause_type": "pledge_clause",
                    "parties_mentioned": ["丙公司", "招商银行"],
                },
            },
            {
                "chunk_id": "en_c1",
                "text": "Receiving Party shall not disclose Confidential Information of Disclosing Party to any third party.",
                "source_question_ids": [],
                "metadata": {
                    "doc_source": "contract_nli_real",
                    "domain": "nda_confidentiality",
                    "language": "en",
                    "clause_type": "confidentiality_role_clause",
                    "parties_mentioned": ["Receiving Party", "Disclosing Party"],
                },
            },
            {
                "chunk_id": "en_c2",
                "text": "Guarantor ABC Corp guarantees Borrower DEF Company repayment obligations to XYZ Bank.",
                "source_question_ids": ["q_en_1"],
                "metadata": {
                    "doc_source": "cuad",
                    "domain": "guarantee",
                    "language": "en",
                    "clause_type": "guarantee_clause",
                    "parties_mentioned": ["ABC Corp", "DEF Company", "XYZ Bank"],
                },
            },
        ]
        # Synthetic orthogonal-ish vectors for deterministic RRF testing
        embs = np.array(
            [
                [1.0, 0.0, 0.0, 0.0],
                [0.2, 0.9, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.2, 0.9],
            ],
            dtype=np.float32,
        )
        return HybridChunkStore(chunks=chunks, embeddings=embs)

    def test_language_isolation_and_bm25_ranking(self):
        store = self._make_sample_store()
        res_zh = store.search_hybrid("中信银行连带责任保证人是谁？", top_k=2, use_vector=False)
        assert len(res_zh) == 2
        assert all(r["metadata"]["language"] == "zh" for r in res_zh)
        assert res_zh[0]["chunk_id"] == "zh_g1"

        res_en = store.search_hybrid("Who is the Guarantor for DEF Company?", top_k=2, use_vector=False)
        assert len(res_en) == 2
        assert all(r["metadata"]["language"] == "en" for r in res_en)
        assert res_en[0]["chunk_id"] == "en_c2"

    def test_closed_book_exclusion_blocks_gold_chunk(self):
        store = self._make_sample_store()
        res = store.search_hybrid(
            "中信银行连带责任保证",
            top_k=1,
            exclude_question_id="q_zh_1",
            use_vector=False,
        )
        assert len(res) == 1
        assert res[0]["chunk_id"] != "zh_g1"

    def test_hybrid_rrf_combines_bm25_and_vector(self):
        store = self._make_sample_store()
        res = store.search_hybrid(
            "Receiving Party obligations",
            top_k=2,
            query_embedding=[0.0, 0.0, 0.99, 0.1],
            use_vector=True,
        )
        assert res[0]["chunk_id"] == "en_c1"
        assert res[0]["recall_mode"] == "hybrid_bm25_vector_rrf"
        assert res[0]["vector_score"] > 0.9

    def test_format_chunk_for_prompt_includes_metadata_header(self):
        from finrolerag.query.hybrid_store import format_chunk_for_prompt

        formatted = format_chunk_for_prompt(
            {
                "chunk_id": "cuad_real_001",
                "context": "No assignment without consent.",
                "metadata": {"doc_source": "cuad_real", "domain": "commercial_contract", "clause_type": "anti_assignment"},
            }
        )
        assert "[cuad_real_001 | cuad_real | commercial_contract | anti_assignment]" in formatted
        assert "No assignment without consent." in formatted


class TestSiliconFlowRerankAndMethods:
    def test_siliconflow_rerank_reorders_candidates(self):
        from finrolerag.query.reranker import siliconflow_rerank

        candidates = [
            {"chunk_id": "c0", "context": "Irrelevant text", "score": 0.9, "metadata": {"domain": "general"}},
            {"chunk_id": "c1", "context": "Guarantor pays lender upon default", "score": 0.4, "metadata": {"domain": "guarantee"}},
        ]
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = {
            "results": [
                {"index": 1, "relevance_score": 0.95},
                {"index": 0, "relevance_score": 0.12},
            ]
        }

        with patch("finrolerag.query.reranker._RERANK_SESSION.post", return_value=mock_resp) as mock_post:
            out = asyncio.run(
                siliconflow_rerank(
                    "Who pays upon default?",
                    candidates,
                    top_k=1,
                    api_key="sk-test-dummy",
                    raise_on_error=True,
                )
            )
            assert mock_post.called
            assert len(out) == 1
            assert out[0]["chunk_id"] == "c1"
            assert out[0]["rerank_score"] == pytest.approx(0.95)
            assert out[0]["rerank_fallback"] is False

    def test_siliconflow_rerank_strict_raises_on_402(self):
        from finrolerag.query.reranker import siliconflow_rerank

        mock_resp = MagicMock()
        mock_resp.status_code = 402
        mock_resp.text = '{"code":30001,"message":"insufficient balance"}'

        with patch("finrolerag.query.reranker._RERANK_SESSION.post", return_value=mock_resp):
            with pytest.raises(RuntimeError, match="402"):
                asyncio.run(
                    siliconflow_rerank(
                        "test query",
                        [{"chunk_id": "c0", "context": "abc", "score": 0.5}],
                        top_k=1,
                        api_key="sk-test-dummy",
                        raise_on_error=True,
                    )
                )

    def test_standard_hybrid_rerank_method_end_to_end(self):
        from finrolerag.methods import get_method
        from finrolerag.query.hybrid_store import HybridChunkStore

        store = HybridChunkStore(
            chunks=[
                {
                    "chunk_id": "c1",
                    "text": "ABC Corp guarantees DEF Company debt to XYZ Bank.",
                    "source_question_ids": [],
                    "metadata": {"doc_source": "cuad", "domain": "guarantee", "language": "en", "clause_type": "guarantee_clause"},
                }
            ]
        )
        method = get_method("standard_hybrid_rerank")
        mock_rerank = AsyncMock(
            return_value=[
                {
                    "chunk_id": "c1",
                    "context": "ABC Corp guarantees DEF Company debt to XYZ Bank.",
                    "metadata": {"doc_source": "cuad", "domain": "guarantee", "clause_type": "guarantee_clause"},
                    "score": 0.92,
                }
            ]
        )
        mock_llm = AsyncMock(return_value="ABC Corp must repay XYZ Bank.")

        with patch("finrolerag.methods.hybrid_rerank.rerank_results", mock_rerank), patch(
            "finrolerag.methods.hybrid_rerank.call_llm_with_retry", mock_llm
        ):
            ans = asyncio.run(
                method(
                    "Who guarantees DEF Company debt?",
                    "",
                    vector_store=store,
                    closed_book=True,
                )
            )
        assert "ABC Corp" in ans
        assert mock_rerank.await_count == 1
        prompt_sent = mock_llm.call_args.args[0]
        assert "[c1 | cuad | guarantee | guarantee_clause]" in prompt_sent

    def test_ours_static_role_rerank_prunes_dynamic_fields_without_mutating_source(self):
        from finrolerag.methods import get_method

        original_he = {
            "entity": "ABC Corp",
            "role": "guarantor",
            "right_or_obligation": "obligation",
            "action": "noisy action",
            "condition": "noisy condition",
            "counterparty": "XYZ Bank",
            "role_transition": {"from": "guarantor", "to": "subrogee"},
        }
        fake_retriever = MagicMock()
        fake_retriever.search.return_value = [{"hyperedge": original_he, "score": 0.8, "query_info": {}}]
        captured_results = {}

        def _capture_format(results):
            captured_results["items"] = results
            return "Entity: ABC Corp | Role: guarantor"

        fake_retriever.format_hyperedges_for_prompt.side_effect = _capture_format

        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = {"results": [{"index": 0, "relevance_score": 0.88}]}
        mock_llm = AsyncMock(return_value="ABC Corp acts as guarantor.")

        method = get_method("ours_static_role_rerank")
        with patch("finrolerag.query.reranker._RERANK_SESSION.post", return_value=mock_resp), patch(
            "finrolerag.methods.ours.static_role_rerank.call_llm_with_retry", mock_llm
        ), patch("finrolerag.query.reranker.get_rerank_config", return_value={"api_key": "sk-dummy", "base_url": "https://api.siliconflow.cn/v1", "model": "BAAI/bge-reranker-v2-m3"}):
            ans = asyncio.run(
                method(
                    "What is ABC Corp's role?",
                    "",
                    retriever=fake_retriever,
                    closed_book=True,
                )
            )

        assert "ABC Corp" in ans
        pruned_he = captured_results["items"][0]["hyperedge"]
        assert pruned_he["role"] == "guarantor"
        assert pruned_he["action"] == ""
        assert pruned_he["condition"] == ""
        assert pruned_he["role_transition"] is None
        # Source hyperedge in retriever must remain unmutated
        assert original_he["action"] == "noisy action"
