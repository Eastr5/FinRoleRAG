"""零成本冒烟测试 (无 LLM / 无网络 / 无数据文件依赖).

用途: 任何重构后跑 `python -m pytest tests/ -q`,确认核心组件没被砸坏。
覆盖: registry 完整性 / char_f1 评分 / 答案后处理 / JSON 解析 / 数据校验规则。
"""
from __future__ import annotations

import pytest


# ============================================================
# 1. Registry 完整性
# ============================================================

class TestRegistries:
    def test_method_registry(self):
        from finrolerag.methods import list_methods

        methods = set(list_methods())
        expected = {
            "naive", "standard", "standard_hybrid_rerank", "hypergraphrag", "role_aware",
            "ours", "ours_routed", "ours_static_role", "ours_static_role_rerank",
            "ours_no_role", "ours_no_action", "ours_no_condition",
            "ours_no_transition", "ours_no_graph",
            "ours_directional", "ours_directional_routed",
            "ours_structure_aware",
        }
        assert methods == expected, f"方法注册表变化: {methods ^ expected}"

    def test_scorer_registry(self):
        from finrolerag.eval import list_scorers

        assert set(list_scorers()) == {"char_f1", "llm_judge", "semantic"}

    def test_agent_registry(self):
        from finrolerag.agents import list_agents

        assert set(list_agents()) == {
            "verify", "diversity_check", "llm_enhance", "extension_pipeline",
        }


# ============================================================
# 2. char_f1 评分器
# ============================================================

class TestCharF1:
    def test_identical_strings(self):
        from finrolerag.eval.char_f1 import compute_all_scores

        s = compute_all_scores("担保人代偿后获得代位权", "担保人代偿后获得代位权")
        assert s["f1"] == pytest.approx(1.0)
        assert s["em"] == pytest.approx(1.0)
        assert s["recall"] == pytest.approx(1.0)
        assert s["precision"] == pytest.approx(1.0)

    def test_disjoint_strings(self):
        from finrolerag.eval.char_f1 import compute_all_scores

        s = compute_all_scores("abc", "xyz")
        assert s["f1"] == 0.0
        assert s["em"] == 0.0

    def test_empty_answer(self):
        from finrolerag.eval.char_f1 import compute_all_scores

        s = compute_all_scores("", "Answer")
        assert s["f1"] == 0.0
        assert s["precision"] == 0.0

    def test_f1_consistency(self):
        """F1 必须严格等于 2PR/(P+R) — 这是论文指标的数学底线."""
        from finrolerag.eval.char_f1 import compute_all_scores

        cases = [
            ("The company is Apple Inc.", "Apple Inc. is the company"),
            ("担保人代偿后获得代位权", "担保人代偿后可向主债务人追偿"),
            ("partial overlap here", "some overlap there"),
        ]
        for ans, gold in cases:
            s = compute_all_scores(ans, gold)
            p, r = s["precision"], s["recall"]
            expected = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
            assert s["f1"] == pytest.approx(expected, abs=1e-10)


# ============================================================
# 3. 答案后处理
# ============================================================

class TestPostprocess:
    def test_strips_answer_prefix(self):
        from finrolerag.pipeline import post_process_answer

        out = post_process_answer("Answer: The guarantor pays the lender.")
        assert out == "The guarantor pays the lender."

    def test_strips_leading_phrase(self):
        from finrolerag.pipeline import post_process_answer

        out = post_process_answer("Based on the context, the lender may accelerate the loan.")
        assert out == "the lender may accelerate the loan."

    def test_drops_template_headers(self):
        from finrolerag.pipeline import post_process_answer

        raw = (
            "Entities: Lender, Borrower\n"
            "Relationships: loan agreement\n"
            "The borrower must repay the loan."
        )
        out = post_process_answer(raw)
        assert out == "The borrower must repay the loan."
        assert "Entities" not in out

    def test_strips_markdown_bold(self):
        from finrolerag.pipeline import post_process_answer

        out = post_process_answer("**The guarantor** pays the debt.")
        assert "**" not in out
        assert "guarantor" in out

    def test_truncates_to_first_sentence(self):
        from finrolerag.pipeline import post_process_answer

        out = post_process_answer("First sentence. Second sentence follows here.")
        assert out == "First sentence."

    def test_empty_input(self):
        from finrolerag.pipeline import post_process_answer

        assert post_process_answer("") == ""


# ============================================================
# 4. LLM JSON 响应解析
# ============================================================

class TestParseJsonResponse:
    def test_fenced_json_block(self):
        from finrolerag.utils.io import parse_json_response

        assert parse_json_response('```json\n{"a": 1}\n```') == {"a": 1}

    def test_raw_json(self):
        from finrolerag.utils.io import parse_json_response

        assert parse_json_response('{"a": 1}') == {"a": 1}

    def test_embedded_json(self):
        from finrolerag.utils.io import parse_json_response

        assert parse_json_response('noise before {"a": 1} noise after') == {"a": 1}

    def test_json_list(self):
        from finrolerag.utils.io import parse_json_response

        assert parse_json_response("[1, 2, 3]") == [1, 2, 3]

    def test_garbage_returns_none(self):
        from finrolerag.utils.io import parse_json_response

        assert parse_json_response("no json here at all") is None
        assert parse_json_response("") is None


# ============================================================
# 5. 代理绕过 (根治 Clash 间歇性超时)
# ============================================================

class TestProxyBypass:
    def test_merges_host_preserving_existing(self):
        from finrolerag.config.paths import _merge_no_proxy

        out = _merge_no_proxy(
            "localhost,127.0.0.1",
            ["http://192.0.2.10:4000/v1", "https://dashscope.aliyuncs.com/x"],
        )
        items = out.split(",")
        assert "localhost" in items and "127.0.0.1" in items  # 原有项保留
        assert "192.0.2.10" in items                          # IP host 提取 (去端口)
        assert "dashscope.aliyuncs.com" in items

    def test_idempotent_no_duplicates(self):
        from finrolerag.config.paths import _merge_no_proxy

        once = _merge_no_proxy("", ["http://192.0.2.10:4000/v1"])
        twice = _merge_no_proxy(once, ["http://192.0.2.10:4000/v1"])
        assert once == twice
        assert twice.split(",").count("192.0.2.10") == 1

    def test_mimo_thinking_disabled(self):
        from finrolerag.config.llm import get_model_extra_params

        # MiMo 必须关闭推理 (否则内部推理掩盖角色结构增益)
        assert get_model_extra_params("mimo-v2.5-pro") == {"thinking": {"type": "disabled"}}
        # V3 (非推理) 与 yy 不注入额外参数
        assert get_model_extra_params("deepseek-chat") == {}
        assert get_model_extra_params("yy_glm") == {}

    def test_deepseek_v4_thinking_toggle(self, monkeypatch):
        from finrolerag.config.llm import get_model_extra_params

        # V4 默认关闭推理 (闭卷主跑)
        monkeypatch.delenv("DEEPSEEK_THINKING", raising=False)
        assert get_model_extra_params("deepseek-v4-pro") == {"thinking": {"type": "disabled"}}
        # 环境变量可翻转为开启 (对照实验)
        monkeypatch.setenv("DEEPSEEK_THINKING", "enabled")
        assert get_model_extra_params("deepseek-v4-flash") == {"thinking": {"type": "enabled"}}
        # 非法值回退到 disabled
        monkeypatch.setenv("DEEPSEEK_THINKING", "garbage")
        assert get_model_extra_params("deepseek-v4-pro") == {"thinking": {"type": "disabled"}}

    def test_configure_sets_no_proxy(self, monkeypatch):
        import os

        from finrolerag.config.paths import configure_proxy_bypass

        monkeypatch.setenv("NO_PROXY", "localhost")
        monkeypatch.setenv("LLM_BASE_URL", "http://192.0.2.10:4000/v1")
        result = configure_proxy_bypass()
        assert "192.0.2.10" in result
        assert os.environ["NO_PROXY"] == os.environ["no_proxy"] == result


# ============================================================
# 6. VerifyAgent 数据校验规则
# ============================================================

def _valid_question() -> dict:
    return {
        "id": "cuad_test_q001",
        "domain": "contract",
        "source": "cuad",
        "context": (
            "GUARANTEE AGREEMENT: The Lender and the Borrower entered into "
            "a loan agreement guaranteed by the Guarantor."
        ),
        "question": "What obligation does the Guarantor have under the agreement?",
        "golden_answer": "The Guarantor must repay the loan if the Borrower defaults.",
        "hidden_labels": {
            "role_sensitive": True,
            "right_obligation": "obligation",
            "condition_trigger": True,
            "roles": ["Guarantor", "Borrower"],
        },
    }


# ============================================================
# 7. run_eval.py 统一入口 (不发 LLM 请求)
# ============================================================

class TestRunEval:
    """验证 run_eval.py 的 argparse / 方法解析 / open-closed 分支可达,
    全程不构建向量库、不发 LLM/embedding 请求。"""

    def test_imports(self):
        import run_eval  # noqa: F401  (conftest 把 scripts/ 加入 path)

    def test_open_book_defaults(self):
        import run_eval

        args = run_eval.build_parser().parse_args(["--setting", "open-book", "--methods", "baselines"])
        args = run_eval.resolve_args(args)
        assert args.setting == "open-book"
        assert args.concurrency == 20
        assert args.request_timeout == 45
        assert args.data_dir == "mini_finrole_eval"

    def test_closed_book_defaults(self):
        import run_eval

        args = run_eval.build_parser().parse_args(["--setting", "closed-book", "--methods", "all"])
        args = run_eval.resolve_args(args)
        assert args.setting == "closed-book"
        assert args.concurrency == 5
        assert args.request_timeout == 120
        assert args.data_dir == "mini_finrole_eval_enhanced"

    def test_method_preset_resolution(self):
        from finrolerag.methods import resolve_method_set

        assert resolve_method_set("baselines") == [
            "naive", "standard", "hypergraphrag", "role_aware", "ours",
        ]
        assert "ours" in resolve_method_set("ablation")
        assert resolve_method_set("ours") == ["ours"]

    def test_single_method_arg(self):
        import run_eval

        args = run_eval.build_parser().parse_args(["--methods", "ours_routed"])
        args = run_eval.resolve_args(args)
        from finrolerag.methods import resolve_method_set

        assert resolve_method_set(args.methods) == ["ours_routed"]

    def test_explicit_overrides_win(self):
        import run_eval

        args = run_eval.build_parser().parse_args(
            ["--setting", "closed-book", "--concurrency", "3", "--request-timeout", "9", "--data-dir", "custom"]
        )
        args = run_eval.resolve_args(args)
        assert args.concurrency == 3
        assert args.request_timeout == 9
        assert args.data_dir == "custom"

    def test_shared_corpus_dedup(self):
        """闭卷协议: 相同 context 合并来源题目 ID."""
        import run_eval

        questions = [
            {"id": "q1", "context": "ctx-A"},
            {"id": "q2", "context": "ctx-A"},
            {"id": "q3", "context": "ctx-B"},
            {"id": "q4", "context": ""},  # 空 context 不入库
        ]
        corpus = run_eval._build_shared_corpus(questions)
        assert set(corpus.keys()) == {"ctx-A", "ctx-B"}
        assert sorted(corpus["ctx-A"]) == ["q1", "q2"]
        assert corpus["ctx-B"] == ["q3"]


# ============================================================
# 8. VerifyAgent 数据校验规则
# ============================================================

class TestVerifyRules:
    def test_valid_question_passes(self):
        from finrolerag.agents.verify import VerificationReport, _verify_one

        report = VerificationReport()
        q = _valid_question()
        _verify_one(q, q["id"], report)
        assert report.errors == 0, [i.message for i in report.issues]

    def test_missing_field_is_error(self):
        from finrolerag.agents.verify import VerificationReport, _verify_one

        report = VerificationReport()
        q = _valid_question()
        del q["golden_answer"]
        _verify_one(q, q["id"], report)
        assert report.errors >= 1
        assert any(i.category == "missing_field" for i in report.issues)

    def test_template_artifact_detected(self):
        from finrolerag.agents.verify import VerificationReport, _verify_one

        report = VerificationReport()
        q = _valid_question()
        q["question"] = "What right does {role_name} have under the agreement?"
        _verify_one(q, q["id"], report)
        assert any("template" in i.category.lower() for i in report.issues), (
            "模板痕迹 {xxx} 未被检出: " + str([i.category for i in report.issues])
        )
