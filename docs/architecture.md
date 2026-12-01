# 系统架构与工程设计

本文档说明 `finrolerag` 的工程分层、扩展机制、控制流与运行保障设计。

## 1. 包职责分层（flat-layout）

仓库采用标准 `pyproject.toml` 管理依赖与打包（`pip install -e ".[dev]"` 即可 `import finrolerag`）。核心包拆分为 8 个单一职责子包：

| 子包 | 职责 | 核心模块 |
|---|---|---|
| `finrolerag/config/` | 纯数据配置与路径常量，无隐式 IO | `llm.py`（模型/供应商注册）、`paths.py`（`.env` 加载与代理绕过）、`agents.py` |
| `finrolerag/llm/` | OpenAI-compatible 异步客户端、重试与限速 | `client.py`（自动供应商路由与同供应商回退）、`rpm_limiter.py`（时间槽限速器） |
| `finrolerag/prompts/` | 集中管理全部提示词模板 | `role_hyperedge.py`、`router.py`、`llm_judge.py`、`decomposer.py`、`reranker.py` |
| `finrolerag/query/` | 查询侧增强与控制流 | `router.py`（关键词 + LLM 兜底路由）、`decomposer.py`、`reranker.py` |
| `finrolerag/methods/` | Protocol + Registry 方法注册中心 | `naive` / `standard` / `hypergraphrag` / `role_aware` / `ours/*`（共 15 种） |
| `finrolerag/eval/` | 评分器注册中心 | `char_f1.py`、`llm_judge.py`、`semantic.py` |
| `finrolerag/pipeline/` | 并发评测执行与答案后处理 | `runner.py`（并发信号量、超时隔离）、`postprocess.py`（去冗余模板头与首句规范化） |
| `finrolerag/agents/` | 数据集质检与保守增强流水线 | `verify.py`、`diversity.py`、`llm_enhance.py`、`pipeline.py` |
| `finrolerag/tracking/` | 实验元数据追踪与断点续跑 | `tracker.py`（`run_manifest.json` / `run_state.json` / checkpoints）、`bootstrap.py` |

## 2. 方法注册表（15 种策略全览）

所有检索/生成方法均实现 `Method` Protocol，并在模块导入时自动注册，评测脚本通过 `--methods <name|preset>` 动态解析：

| 类别 | 方法名 | 机制说明 |
|---|---|---|
| 基础对照 | `naive` | 闭卷下不检索，仅靠参数化知识盲答；作为衡量检索净增益的零点 |
| 基础对照 | `standard` | 基于共享语料库向量的标准 Top-K RAG |
| 基础对照 | `hypergraphrag` | 通用超图检索基线（实体匹配 + 超边上下文注入） |
| 基础对照 | `role_aware` | 浅层角色感知检索基线 |
| 主方法与控制 | `ours` | 完整角色超图检索（关键词 5 维加权 + 向量语义 + 角色图遍历 + 角色/动作/条件/转换全量字段） |
| 主方法与控制 | `ours_static_role` | 极简变体：仅保留实体与静态角色信息，去除动作/条件/转换等冗余字段 |
| 主方法与控制 | `ours_routed` | 引入 Query Router：事实题走基础路径，多主体角色题才激活角色结构检索 |
| 方向与结构探索 | `ours_directional` | 在检索与上下文格式化中显式注入主客体方向编码 |
| 方向与结构探索 | `ours_directional_routed` | 显式方向编码 + Query Router 控制 |
| 方向与结构探索 | `ours_structure_aware` | 受 HyperGraphPro 启发，结合语义相关性与实体区分度对候选超边重排 |
| 组件消融 | `ours_no_role` / `ours_no_action` / `ours_no_condition` / `ours_no_transition` / `ours_no_graph` | 逐项剥离单个结构组件，用于定位收益来源与负向副作用源头 |

### 扩展新方法（2 步完成）

1. 在 `finrolerag/methods/` 下新建模块，实现满足 `Method` Protocol 的类并调用 `register_method(MyMethod())`。
2. 在 `finrolerag/methods/__init__.py` 中导入该模块，即可直接通过 `scripts/run_eval.py --methods my_method` 参评。

## 3. 查询路由与控制流设计

`finrolerag/query/router.py` 采用**低成本规则前置 + 置信度不足时 LLM 兜底**的两段式策略：
- 先基于中英文金融角色词典（担保人/保证人/借款人/贷款人/出质人/保理商/承租人/代位/追偿等）与多跳触发词打分，给出 `role_query` / `multi_hop_query` / `factual_query` 分类及置信度。
- 仅在 `method="auto"` 且规则置信度低于 `0.6` 时才调用 LLM 做精细路由；若 LLM 异常则平滑回退到规则结果，避免路由层成为单点故障。

## 4. 数据治理 Agent 流水线

`finrolerag/agents/` 将数据检查与增强拆成 3 个独立环节，遵循“规则兜底优先、LLM 调用保守”的原则：
- **`verify`（纯规则，零 LLM 成本）**：检查必填字段、长度约束、ID 唯一性、残留 `{placeholder}` 模板痕迹、domain 合法性与 `hidden_labels` 一致性。
- **`diversity_check`（纯规则，零 LLM 成本）**：按 `(source, domain)` 分桶统计角色组合、实体频次与模板句式重复率，自动标出低多样性桶。
- **`llm_enhance`（默认 `dry_run`）**：默认只生成改写候选与 Prompt 报告，必须显式传入 `--apply` 才会发起 LLM 调用，且硬性禁止改写 `hidden_labels`，避免数据污染。

## 5. 评测稳定性工程细节

- **多供应商统一封装与推理开关**：`finrolerag/config/llm.py` 动态读取环境变量并按模型名路由至 DeepSeek / DashScope / 自定义 OpenAI-compatible 网关；针对默认开启思考链的模型（如 `deepseek-v4-*`、`mimo-v2.5-pro`），通过 `get_model_extra_params()` 显式控制 `thinking` 开关，保证非推理对照实验口径干净。
- **异步 RPM 限速器**：`finrolerag/llm/rpm_limiter.py` 通过预约时间槽精确控制请求速率，配合指数退避与 429 额外退避，避免高并发评测触发限流雪崩。
- **本地代理自动绕过**：`finrolerag/config/paths.py` 在 `load_env()` 时自动将配置的国内直连 API 域名合并至 `NO_PROXY`，避免本地代理导致的间歇性超时。
- **大线程池执行器**：`finrolerag/llm/client.py` 使用独立 `ThreadPoolExecutor`（默认 256 workers，可通过 `LLM_EXECUTOR_WORKERS` 覆盖），避免 `requests` 同步调用受限于 Python 默认小线程池。
