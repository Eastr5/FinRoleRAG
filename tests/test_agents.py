import json
import sys
from unittest.mock import AsyncMock

import pytest

from finrolerag.agents import __main__ as cli
from finrolerag.agents import get_agent, llm_enhance
from finrolerag.agents.verify import verify_dataset


def loan_question():
    return {
        "id": "selfbuilt_banking_001",
        "source": "selfbuilt",
        "domain": "banking",
        "context": "甲公司委托乙银行按合同向丙公司发放贷款，贷款信用风险由委托人承担。",
        "question": "这笔贷款的信用风险由谁承担？",
        "golden_answer": "甲公司承担信用风险。",
        "hidden_labels": {"role_sensitive": True, "right_obligation": "obligation",
                          "condition_trigger": False, "roles": ["委托人"]},
    }


def test_verify_counts_failed_rows_including_duplicate_ids():
    valid = loan_question()
    invalid = {**valid, "id": "duplicate", "hidden_labels": {}}
    report = verify_dataset([valid, invalid, invalid])
    assert report.total == 3 and report.errors > 3 and report.passed == 1


@pytest.mark.parametrize("mode", ["check", "enhance_dry"])
def test_cli_reports_diversity_failure_after_successful_verify(mode, tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["agents", "--mode", mode, "--input-dir", "."])
    monkeypatch.setattr(
        get_agent("diversity_check"), "run",
        lambda payload: {"status": "failed", "error": "diversity check failed"},
    )
    assert cli.main() == 1
    assert "diversity check failed" in capsys.readouterr().out.splitlines()[-1]


def test_apply_cli_writes_reports_and_preserves_last_success_on_failure(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "load_env", lambda: None)
    source = tmp_path / "input"
    source.mkdir()
    question = loan_question()
    original = {**question, "context": "{borrower}应当清偿借款本息。"}
    (source / "loans.json").write_text(json.dumps([original]), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", [
        "agents", "--apply", "--input-dir", "input", "--output-dir", "output",
        "--quality-report", "quality.json", "--diversity-report", "diversity.json",
        "--enhance-apply-report", "apply.json",
    ])
    rewrite = AsyncMock(return_value=json.dumps(question))
    monkeypatch.setattr(llm_enhance, "call_llm_with_retry", rewrite)
    assert cli.main() == 0
    rewrite.assert_awaited_once()
    output = tmp_path / "output/loans.json"
    assert json.loads(output.read_text(encoding="utf-8")) == [question]
    assert all((tmp_path / name).is_file() for name in ("quality.json", "diversity.json", "apply.json"))

    rewrite.side_effect = RuntimeError("model offline")
    assert cli.main() == 1
    report = json.loads((tmp_path / "apply.json").read_text(encoding="utf-8"))
    assert report["loans.json"]["failed"] == 1
    assert "model offline" in report["loans.json"]["failures"][0]["error"]
    assert json.loads(output.read_text(encoding="utf-8")) == [question]
