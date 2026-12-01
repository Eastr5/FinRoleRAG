# 运行与复现指南

本文档提供从零成本离线验货到完整在线闭卷评测的推荐命令。

## 1. 环境准备

```bash
# 方式 A：pip（推荐，支持 Python 3.10+）
pip install -e ".[dev]"

# 方式 B：conda
conda env create -f environment.yml
conda activate finrolerag
```

## 2. 零成本离线验货（无需 API Key）

```bash
# 1) 运行 33 个离线单元测试
pytest tests/ -q

# 2) 基于落盘结果重算闭卷显著性、跨家族混淆率与裁判一致性，并展示真实案例
python scripts/demo_offline_report.py

# 3) 仅重算 Phase 4 主实验 Paired Bootstrap 显著性
python scripts/analysis/analyze_significance.py results/phase4_closedbook/2026-06-13_541_all_deepseek_v4pro

# 4) 运行数据集规则质检与多样性检查 Agent（零 LLM 调用）
python -m finrolerag.agents --mode check --input-dir data/mini_finrole_eval_cleaned
```

## 3. 在线评测配置与冒烟测试

复制 `.env.example` 为 `.env`，配置需要调用的模型供应商密钥（如 `DEEPSEEK_API_KEY`、`DASHSCOPE_API_KEY`）：

```bash
cp .env.example .env
```

放量前先跑小规模闭卷冒烟，确认凭据与限速配置正常：

```bash
python scripts/tools/smoke_test.py
```

## 4. 完整闭卷评测流水线

### 4.1 构建共享语料库 Embedding（首次闭卷评测前执行）

```bash
python scripts/build/build_shared_corpus.py
```

脚本会将 541 题的 `context` 去重汇总并生成 `data/shared_corpus/shared_corpus_with_embeddings.json`（已列入 `.gitignore`，不提交至版本库）。

### 4.2 运行闭卷对比与消融评测

使用统一入口 `scripts/run_eval.py`（或编排入口 `scripts/run_pipeline.py`）：

```bash
# 运行核心基线对照（naive / standard / hypergraphrag / role_aware / ours）
python scripts/run_eval.py \
  --setting closed-book \
  --methods baselines \
  --dataset all \
  --preferred-model deepseek-v4-pro \
  --concurrency 10

# 运行全部 15 个已注册方法
python scripts/run_eval.py \
  --setting closed-book \
  --methods all \
  --dataset all \
  --preferred-model deepseek-v4-pro \
  --concurrency 10

# 仅跑单个方法并支持断点续跑
python scripts/run_eval.py \
  --setting closed-book \
  --methods ours_routed \
  --dataset all \
  --preferred-model deepseek-v4-pro \
  --resume
```

开启推理对照实验时，通过环境变量切换：

```bash
# Linux / macOS
DEEPSEEK_THINKING=enabled python scripts/run_eval.py --setting closed-book --methods baselines --preferred-model deepseek-v4-pro

# PowerShell
$env:DEEPSEEK_THINKING="enabled"
python scripts/run_eval.py --setting closed-book --methods baselines --preferred-model deepseek-v4-pro
```

### 4.3 运行方向敏感角色混淆诊断

对闭卷输出结果运行 context-grounded 方向判定：

```bash
python scripts/analysis/role_confusion_judge.py \
  results/phase4_closedbook/2026-06-13_541_all_deepseek_v4pro/results_phase4_hypergraphrag.json \
  --judge-model deepseek-v4-pro \
  --concurrency 20
```

### 4.4 数据审计与增强 Agent

```bash
# 1) 自动审计 golden 答案与 context 角色方向一致性
python scripts/analysis/golden_screen.py --judge-model deepseek-v4-pro

# 2) LLM 数据增强干跑（只生成候选与 prompt，不调 LLM）
python -m finrolerag.agents --mode enhance_dry --max-candidates 20
```

## 5. Run 目录结构说明

所有新发起的在线实验默认写入 `results/runs/<timestamp>_<stage>_<dataset>_<method>_<model>/`（已被 `.gitignore` 忽略，避免临时跑批结果污染仓库），包含 `run_manifest.json`、`run_state.json`、`artifacts/` 与 `checkpoints/`。
