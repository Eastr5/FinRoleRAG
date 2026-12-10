# 运行与复现指南

本文档提供从零成本离线验货到在线公告与合同评测的推荐命令。

## 1. 环境准备

```bash
# 方式 A：pip（推荐，支持 Python 3.10+）
pip install -e ".[dev]"

# 方式 B：conda
conda env create -f environment.yml
conda activate finrolerag
```

### 启动交互工作台

在项目根目录执行：

```bash
pip install -e ".[web]"
python -m finrolerag.workbench
```

打开 [本地工作台](http://127.0.0.1:8765/)，输入问题或选择示例。默认模式直接检索公告和合同原文，展示主体范围、BM25 候选、合并顺序与引用。披露文件有歧义时可点选文件继续，也可补充日期。可用 `--port` 更换端口，或用 `--data-dir` 指向另一份项目 `data` 目录。`data/guarantee_2024/` 存在时，工作台会加载第三套语料：30 家公司的 2024 年担保公告（434 份、4,167 段），来自 `探索性分析/guarantee_2024`；修改试点数据后用 `python -X utf8 scripts/build_guarantee_corpus.py` 重新打包。

运行 `python scripts/analysis/check_workbench_queries.py`，可用 150 道标注公告题和每题六种问法复查本地工作台。输出按问法统计直接回答、澄清次数、引用目标公告及标注证据段的次数，以及澄清选项包含目标公告的次数。

在运行服务的本机打开[模型设置](http://127.0.0.1:8765/settings)，可配置担保主体提取。保存会更新工作台进程和数据目录上一级的 `.env`，下次查询即生效。页面只显示密钥的配置状态。相同地址下留空会保留密钥，可勾选清除；换地址需要重新填写对应密钥。

| 环境变量 | 用途 |
|---|---|
| `GUARANTEE_SUBJECT_ENABLED` | `1` 允许按需提取，`0` 关闭。 |
| `MISTRAL_BASE_URL` | 明确配置的接口地址，例如 `https://api.mistral.ai/v1`。 |
| `GUARANTEE_SUBJECT_MODEL` | 该端点提供的模型 ID，默认 `deepseek-v4-1-flash-1017`。接口需支持结构化 JSON 输出。 |
| `MISTRAL_API_KEY` | 该地址对应的密钥，本机免鉴权端点可留空。 |

切换到“模型增强”后，担保查询先走规则。题面有借款、授信等线索，但主体仍待辨认且有多份候选公告时，工作台才发送当前题面。已选公告、仅一份候选、仅询问角色身份及本地模式均直接检索。模型返回的名称需要能在题面中找到，缩小候选范围前还会核对公告是否提到各个主体。请求失败时沿用原检索范围，在“解析问题”轨迹中可查看处理方式。

这四项接受启动进程已有的环境变量。通过设置页保存后以该次设置为准。直接编辑 `.env` 中由文件管理的值，也会在下次读取设置或在线查询时同步。其他服务按第 3 节配置并重启。`LLM_MODEL_NAME` 指定回答模型，首次使用向量服务时会在 `results/runs/workbench/` 建立索引缓存。

## 2. 零成本离线验货（无需 API Key）

```bash
# 1) 运行离线回归测试（含 Chunk Corpus v2 元数据、双语 BM25/RRF 与 Mock 重排校验）
pytest tests/ -q

# 2) 从落盘回答和实际检索片段重算公告与合同指标，查看公告案例
python scripts/demo_offline_report.py

# 3) 复查历史闭卷对照中普通检索、浅层角色关键词与盲答的差异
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

## 4. 公告与合同评测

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

# 用相同标注验证六种查询表达，可选输出逐题命中记录
python scripts/analysis/check_finann_queries.py --details results/runs/query_details.json

# 使用真实混合检索和 BGE 重排验证改写（需要向量和重排服务）
python scripts/run_real_finann_bench.py --query-variant stock_code --retrieval-only

# 复算指定新跑次，run-dir 取命令打印的目录
python scripts/analysis/rescore_real_finann.py --run-dir <run_dir>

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

# 从实际送入模型的五段复算合同检索（默认读取仓库历史跑次，无需 API）
python scripts/analysis/score_in_corpus_multimetric.py --retrieval-only

# 2) 运行多维确定性指标验收（Entity-F1 / 是非极性一致率 / BGE-M3 语义相似度 / 串台率）
python -u scripts/analysis/score_in_corpus_multimetric.py --run-dir <run_dir>

# 3) 重新生成双通道架构图与多维对比图（assets/fig3_*.png, assets/fig4_*.png）
python scripts/analysis/gen_phase5_charts.py
```

### 4.4 运行闭卷混合召回 + 重排对照实验（Chunk Corpus v2）

```bash
python scripts/run_eval.py \
  --setting closed-book \
  --corpus-v2 \
  --data-dir mini_finrole_eval_cleaned \
  --methods hybrid_bench \
  --preferred-model deepseek-v4-flash \
  --concurrency 16
```

### 4.5 数据审计与增强 Agent

```bash
# 1) 自动审计 golden 答案与 context 角色方向一致性
python scripts/analysis/golden_screen.py results/phase4_closedbook/2026-06-13_541_all_deepseek_v4pro/results_phase4_standard.json --judge-model deepseek-v4-pro

# 2) LLM 数据增强干跑（只生成候选与 prompt，不调 LLM）
python -m finrolerag.agents --mode enhance_dry --max-candidates 20
```

## 5. Run 目录结构说明

通用评测脚本 `run_eval.py` 使用 `results/runs/` 下的实验跟踪目录。公告在线跑次写入 `results/runs/real_finann/<variant>/<fingerprint>/`，合同在线跑次写入 `results/runs/in_corpus/<fingerprint>/`。指纹包含输入数据、模型、服务地址、提示词和相关实现版本。公告生成逐条校验题目、实际上下文、模型及原始输出。有效命中会以当前清洗器重新生成 `prediction`。新跑次不使用历史目录作为默认输出路径。

公告历史数据包括 400 份披露、1,198 段、150 题和每个方法实际返回的 Top-5。历史文件 `results_*.json` 只有清洗后的预测，`field_eval.json` 给出对它们的独立字段复评。新跑次同时保留 `raw_prediction`、`prediction` 和模型名。原始问法及五种改写使用相同的源题、文档和证据标注。真实用户问句和独立新时期的标注需要另行收集。
