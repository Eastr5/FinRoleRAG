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
# 1) 运行 42 个离线单元测试（含 Chunk Corpus v2 元数据、双语 BM25/RRF 与 Mock 重排校验）
pytest tests/ -q

# 2) 基于落盘结果重算闭卷显著性、跨家族混淆率与裁判一致性，并展示真实案例
python scripts/demo_offline_report.py

# 3) 仅重算 Phase 4 主实验 Paired Bootstrap 显著性
python scripts/analysis/analyze_significance.py results/phase4_closedbook/2026-06-13_541_all_deepseek_v4pro

# 4) 运行数据集规则质检与多样性检查 Agent（零 LLM 调用）
python -m finrolerag.agents --mode check --input-dir data/mini_finrole_eval_cleaned
```

## 3. 在线评测配置与冒烟测试

复制 `.env.example` 为 `.env`，配置需要调用的模型供应商密钥（如 `DEEPSEEK_API_KEY`、`SILICONFLOW_API_KEY`）：

```bash
cp .env.example .env
```

放量前先跑小规模闭卷冒烟，确认凭据与限速配置正常：

```bash
python scripts/run_eval.py --setting closed-book --methods standard --data-dir mini_finrole_eval_cleaned --max-questions 3 --preferred-model deepseek-v4-pro --no-semantic
```

## 4. 完整闭卷评测流水线

### 4.1 构建 Chunk Corpus v2 向量缓存（首次混合召回 + 重排评测前执行）

```bash
# 使用硅基流动 BAAI/bge-m3 为 1,000 条 Chunk v2 生成向量缓存（不提交至版本库）
python scripts/embed_chunk_corpus_v2.py
```

### 4.2 运行真实 A 股上市公司长公告三步消融（主推，`RealFinAnn-RAG`）

```bash
# 1) 从官方 ChFinAnn Data.zip 重建 400 份公告 / 1,198 切块 / 150 题评测集（已预生成于 data/real_finann_bench/）
python scripts/build_real_finann_bench.py --zip-path /path/to/Doc2EDAG_Data.zip

# 2) 运行三步消融（standard_hybrid_rerank vs header_enriched vs doc_scoped_dual_channel）
python -u scripts/run_real_finann_bench.py \
  --model deepseek-v4-flash \
  --concurrency 16 \
  --rerank-workers 3

# 3) 离线复算精确多维指标与提取高对比度真实案例（零 API Key）
python scripts/analysis/rescore_real_finann.py
python scripts/analysis/inspect_real_finann.py

# 4) 重新生成三步消融对比图（assets/fig5_real_finann_ablation.png）
python scripts/analysis/gen_real_finann_chart.py
```

### 4.3 运行 1,000 条中英混合压力测试库双通道对比（`Chunk Corpus v2`）

```bash
# 1) 在 1,000 条 Chunk Corpus v2 上对比 standard_hybrid_rerank vs entity_scoped_hybrid_rerank
python -u scripts/run_in_corpus_bench.py \
  --model deepseek-v4-flash \
  --concurrency 16 \
  --resume

# 2) 运行多维确定性指标验收（Entity-F1 / 是非极性一致率 / BGE-M3 语义相似度 / 串台率）
python -u scripts/analysis/score_in_corpus_multimetric.py

# 3) 重新生成双通道架构图与多维对比图（assets/fig3_*.png, assets/fig4_*.png）
python scripts/analysis/gen_phase5_charts.py
```

### 4.3 运行闭卷混合召回 + 重排对照实验（Chunk Corpus v2）

```bash
python scripts/run_eval.py \
  --setting closed-book \
  --corpus-v2 \
  --data-dir mini_finrole_eval_cleaned \
  --methods hybrid_bench \
  --preferred-model deepseek-v4-flash \
  --concurrency 16
```

### 4.4 运行闭卷全量对比与消融评测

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
