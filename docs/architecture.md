# 系统架构与工程设计

## 公告检索

`scripts/run_real_finann_bench.py` 在同一批公告和问题上运行三种方法。原始基线对正文做 BM25 与向量混合召回，再用 BGE 重排。第二种方法在每段前补上公司、证券代码和披露日期，使用相同的召回和重排步骤。

双通道方法通过 `finrolerag/query/filings.py` 从问题识别发行人和日期。通道 A 对局部候选做相关性、日期与主体打分，最多取三段。通道 B 从全局重排结果中去重补足五段。生成器接收最终段落，新跑次同时记录段落 ID、所属通道、原始回答和清洗后的回答。

## 合同检索

`scripts/run_in_corpus_bench.py` 使用 `HybridChunkStore` 对中英文条款做语言过滤、BM25 与向量召回，并通过倒数排名融合（RRF）合并候选。具名主体问题会另外检索与问题实体匹配的条款，按主体覆盖度和 BGE 相关性重排。评测按最终送入模型的 `fed_chunk_ids` 复算 Recall@K 和 MRR@5。

## 通用对照方法

`scripts/run_eval.py` 通过 `finrolerag/methods/` 注册表调用四种对照方法。`naive` 直接问答，`standard` 使用向量检索，`standard_hybrid_rerank` 使用混合召回与重排。`role_aware` 使用题目标注中的角色词调整排序，供诊断对照。公告三步消融和合同双通道对照各有独立的运行入口。

## 查询路由工具

`finrolerag/query/router.py` 采用**低成本规则前置 + 置信度不足时 LLM 兜底**的两段式策略：
- 先基于中英文金融角色词典（担保人/保证人/借款人/贷款人/出质人/保理商/承租人/代位/追偿等）与多跳触发词打分，给出 `role_query` / `multi_hop_query` / `factual_query` 分类及置信度。
- 仅在 `method="auto"` 且规则置信度低于 `0.6` 时才调用 LLM 做精细路由；若 LLM 异常则平滑回退到规则结果，避免路由层成为单点故障。

## 数据治理 Agent 流水线

`finrolerag/agents/` 将数据检查与增强拆成 3 个独立环节，遵循“规则兜底优先、LLM 调用保守”的原则：
- **`verify`（纯规则，零 LLM 成本）**：检查必填字段、长度约束、ID 唯一性、残留 `{placeholder}` 模板痕迹、domain 合法性与 `hidden_labels` 一致性。
- **`diversity_check`（纯规则，零 LLM 成本）**：按 `(source, domain)` 分桶统计角色组合、实体频次与模板句式重复率，自动标出低多样性桶。
- **`llm_enhance`（默认 `dry_run`）**：默认只生成改写候选与 Prompt 报告，必须显式传入 `--apply` 才会发起 LLM 调用，且硬性禁止改写 `hidden_labels`，避免数据污染。

## 评测运行配置

- **多供应商统一封装与推理开关**：`finrolerag/config/llm.py` 动态读取环境变量并按模型名路由至 DeepSeek / DashScope / 自定义 OpenAI-compatible 网关；针对默认开启思考链的模型（如 `deepseek-v4-*`、`mimo-v2.5-pro`），通过 `get_model_extra_params()` 显式控制 `thinking` 开关，保证非推理对照实验口径干净。
- **异步 RPM 限速器**：`finrolerag/llm/rpm_limiter.py` 通过预约时间槽精确控制请求速率，配合指数退避与 429 额外退避，避免高并发评测触发限流雪崩。
- **本地代理自动绕过**：`finrolerag/config/paths.py` 在 `load_env()` 时自动将配置的国内直连 API 域名合并至 `NO_PROXY`，避免本地代理导致的间歇性超时。
- **大线程池执行器**：`finrolerag/llm/client.py` 使用独立 `ThreadPoolExecutor`（默认 256 workers，可通过 `LLM_EXECUTOR_WORKERS` 覆盖），避免 `requests` 同步调用受限于 Python 默认小线程池。
