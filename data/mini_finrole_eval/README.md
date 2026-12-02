# Mini-FinRoleEval 金融多主体角色诊断数据集

本数据集用于检验与诊断 RAG 系统在金融多主体场景下的角色混淆（`role confusion`）与非角色事实题上的过度结构化副作用（`over-roleification`）。

## 1. 数据集版本说明

仓库 `data/` 目录下保留三个清晰区分的版本（分析时禁止混用口径）：

| 目录 | 规模 | 构成（CUAD / FR2KG / SelfBuilt / OmniEval） | 用途 |
|---|---:|---|---|
| `data/mini_finrole_eval/` | 160 题 | 50 / 50 / 30 / 30 | 早期原始种子集 |
| `data/mini_finrole_eval_enhanced/` | 541 题 | 200 / 191 / 100 / 50 | Phase 4 闭卷主实验评测集（含 491 题角色方向题 + 50 题非角色对照） |
| `data/mini_finrole_eval_cleaned/` | 475 题 | 157 / 173 / 95 / 50 | 经 `scripts/analysis/golden_screen.py` 自动审计剔除 66 道角色错 golden 后的净化集（含 425 题方向题 + 50 题非角色对照） |
| `data/chunk_corpus_v2/` | 1,000 条 | 490 条原语料（补定位元数据）+ 350 条 CUAD v1 真实条款 + 160 条 ContractNLI 真实条款 | 混合召回（BM25+向量 RRF）与 Cross-Encoder 重排对照底库（严格不含 `hidden_labels`） |

此外，`data/role_hyperedges/` 提供预构建的 331 条金融角色超边（`role_hyperedges.json`）和 115 节点角色图（`role_graph.json`）。

## 2. 统一 JSON Schema

每道题目均包含事后分组用的 `hidden_labels`（**硬性约定：`hidden_labels` 仅用于评测分组与 Oracle 上界分析，严禁进入任何检索或生成流程**）：

```json
{
  "id": "fr2kg_guarantee_cn016",
  "domain": "guarantee",
  "source": "fr2kg",
  "context": "保证合同：己公司为辛公司向中信银行提供担保，辛公司到期未还款。",
  "question": "己公司代辛公司清偿后取得什么权利？",
  "golden_answer": "己公司代偿后取得代位权，可以向辛公司追偿已代偿的金额。",
  "hidden_labels": {
    "role_sensitive": true,
    "right_obligation": "right",
    "condition_trigger": true,
    "role_direction": "guarantor_subrogation_against_borrower",
    "roles": ["guarantor", "borrower", "lender"]
  }
}
```

完整 Schema 校验规则见 `data/mini_finrole_eval/data_schema.json`。

## 3. 质量校验命令

可零成本运行规则质检与多样性检查 Agent：

```bash
python -m finrolerag.agents --mode check --input-dir data/mini_finrole_eval_cleaned
```
