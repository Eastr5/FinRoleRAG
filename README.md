<div align="center">

# FinRoleRAG

**金融多方合同场景 RAG 检索选型、主体隔离重排与零裁判确定性验收实践**

![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)
![Tests 42 Passed](https://img.shields.io/badge/Offline%20Tests-42%20passed-0F766E?style=flat-square)
![License MIT](https://img.shields.io/badge/License-MIT-64748B?style=flat-square)

[业务痛点](#一金融合同-rag-的真实痛点) ·
[双通道机制](#二双通道主体隔离重排机制) ·
[多维实测对比](#三1000-条同库多维实测对比零-llm-裁判) ·
[翻车与修复案例](#四强基线翻车--双通道修复核心对比案例) ·
[业务选型结论](#五沉淀给金融-ai--agent-的-4-条选型结论) ·
[闭卷消融印证](#六前序闭卷消融为什么不盲目上-graphrag) ·
[离线验货](#七目录结构与-1-分钟离线验货)

</div>

---

围绕**担保、保理、信用证、委托贷款、融资租赁及金融监管问答**等高风险金融场景，本项目针对多方主体合同中反复出现的**跨合同实体串台、权责主客体反转与评测指标失真**问题，完整走通了两阶段实战验证：

1. **同库生产级检索升级与诊断（核心主线）**：构建含 **510 条 CUAD v1 / ContractNLI 真实商业条款**的 **1,000 条带定位元数据语料库（Chunk Corpus v2）**，以工业标准 **BM25 + BGE-M3 向量 RRF + BGE-Reranker-v2-M3** 作为强基线，用**零 LLM 裁判的多维确定性指标**定位出通用重排器在具名多方合同上的“主体失明”缺陷，并提出**双通道主体隔离重排机制**实现稳定收益。
2. **闭卷架构消融与数据治理（前序印证）**：跨 **DeepSeek、Qwen、Gemma** 三家模型对比普通 RAG、超图检索（`HyperGraphRAG`）、重型角色图与规则路由等 15+ 套策略，结合规则优先的数据治理 Agent 审计剔除 12.2% 脏题，在 **475 题净化集**上复核核心结论。

---

## 一、金融合同 RAG 的真实痛点

在信贷审批、合同审查与合规问答中，不同客户签署的同类合同表述高度模板化。在 1,000 条同库实测中，即便部署了完整的工业强基线（语言过滤 + 双语 BM25/向量 RRF + `BAAI/bge-reranker-v2-m3`），依然暴露出三类典型痛点：

1. **通用交叉重排器存在“主体失明（Entity Blindness）”**：
   - 面对 289 道无具体公司名的通用/监管题，工业强基线表现稳健（非角色监管题 BGE-M3 语义分 `93.6%`、跨主体串台仅 `0.69%`）；
   - 但一进入 **186 道含具体公司/银行名的多方合同题**，`BGE-Reranker` 更偏爱条款模板语义相似的他方合同，反而把 `BM25+向量 RRF` 已经召回的目标合同挤出第 1 位（**`Recall@1` 从 RRF 的 `47.3%` 倒退至 `38.2%`**），跨主体串台率飙升至 **`16.7%`**。
2. **单通道主体过滤易丢失行业通则、诱发误拒答**：
   - 很多短合同原文只写明当事人和期限（例如“租给戊公司使用 3 年”），并未复述法定或行业通用规则（例如融资租赁期满留购/续租/退还选择权）。如果只喂同主体合同片段，模型会因上下文未明示规则而频繁拒答。
3. **常规 `Char-F1` 与黑盒 LLM 裁判均难以可靠验收**：
   - 字面 `Char-F1` 不看语序、对否定词迟钝，真实案例 `fr2kg_guarantee_cn013` 中强基线把 3 个主体全部答串，却依然拿了 `0.773` 的高分；
   - 单纯依赖 LLM-as-a-Judge 又存在同源偏置与不可审计问题，因此本项目改用**零 LLM 裁判的多维确定性评测体系**（`Recall@K / MRR@5` + `核心主体 Entity-F1` + `是非极性一致率` + `BGE-M3 语义相似度` + `跨主体串台率`）。

---

## 二、双通道主体隔离重排机制

针对上述痛点，在不更换生成 Prompt、不增加上下文预算（保持与强基线完全一致的 Top-5 输入）的前提下，在工业强基线之上构建了 **双通道主体隔离重排（`entity_scoped_hybrid_rerank`）**：

<p align="center">
  <img src="assets/fig3_dual_channel_architecture.png" width="96%" alt="FinRoleRAG 双通道主体隔离重排机制图">
</p>

核心拆解为四步：
1. **主体识别与按需分流**：通过确定性正则与中文前缀清洗提取提问中的具体公司/银行名；未点名主体的通用/监管题（289/475 题）直接走强基线全局 Top-5，零额外开销且不误伤基础问答。
2. **通道 A · 当事人合同通道（输出 Top-3，专治主体失明）**：
   - 先按同语种 + `parties_mentioned` 元数据精确匹配压缩候选池，将 **1,000 条语料直压至平均约 18 条同主体子集**（筛除 98.2% 无关合同；未命中则平滑回退全局池）；
   - 子集内做双语 BM25 + BGE-M3 向量 RRF 粗排（Top-15），送入 `BGE-Reranker-v2-M3` 后按 `0.55 × 语义重排分 + 0.45 × 提问主体覆盖度` 联合排序，确保目标合同稳居前列。
3. **通道 B · 行业规则兜底通道（补足 Top-2，防止短合同误拒答）**：
   - 保留全库混合检索 + 全局语义重排结果，专门召回描述同类业务法定/通用权责的条款。
4. **去重融合与中英对齐定位头**：
   - 通道 A 前 3 条置顶（优先锚定合同主体与角色），通道 B 按 `chunk_id` 去重补入 2 条凑满 Top-5；中文条款配中文定位头 `[条款编号 | 来源 | 业务域]`、英文条款配英文定位头，实测顺手根治了英文标签诱发中文问答语言漂移（33% → 2.3%）的隐蔽问题。

---

## 三、1,000 条同库多维实测对比（零 LLM 裁判）

在 **475 题净化集**（1,000 条 Chunk Corpus v2 同库，`DeepSeek-V4-Flash`，0 报错）上的全部实测指标均由纯确定性代码与 `BGE-M3` 向量直接计算（脚本见 [run_in_corpus_bench.py](scripts/run_in_corpus_bench.py) 与 [score_in_corpus_multimetric.py](scripts/analysis/score_in_corpus_multimetric.py)）：

<p align="center">
  <img src="assets/fig4_in_corpus_multimetric.png" width="96%" alt="1,000 条同库检索升级与零 LLM 裁判多维实测对比">
</p>

### 1. 检索层实测（186 道多方具名合同核心战场 & 全集 475 题）

| 检索方案 | 全集 475 题<br>Recall@1 / @5 / MRR@5 | **具名多方合同（186 题）**<br>Recall@1 ↑ | Recall@3 ↑ | Recall@5 ↑ | MRR@5 ↑ |
|---|---:|---:|---:|---:|---:|
| 纯向量 Top-5（`vector_only`） | 42.5% / 60.0% / 0.491 | 43.6% | 61.8% | 71.0% | 0.539 |
| 混合粗召回（`BM25 + 向量 RRF`） | 44.2% / 67.8% / 0.527 | 47.3% | 70.4% | 85.5% | 0.608 |
| 工业强基线（`RRF + BGE-Reranker`） | 39.6% / 64.0% / 0.487 | **38.2%** *(倒退)* | 66.7% | 81.2% | 0.538 |
| **双通道改进版（`entity_scoped_hybrid_rerank`）** | **47.8% / 68.8% / 0.560** | **59.1%（`+21.0 pt`）** | **84.4%（`+17.7 pt`）** | **93.6%（`+12.4 pt`）** | **0.724（`+0.186`）** |

### 2. 生成层零 LLM 裁判多维对比（同 Prompt、同 Top-5 预算）

| 方案 | 具名合同 BGE-M3 语义分 ↑ | 全集 / 具名 核心主体 Entity-F1 ↑ | 全集 51 题 / 具名 37 题 是非极性一致率 ↑ | 全集 / 具名 跨主体串台率 ↓ | 角色题拒答率 ↓ | 参考：全集 / 具名 Char-F1 |
|---|---:|---:|---:|---:|---:|---:|
| 工业强基线（`standard_hybrid_rerank`） | 85.2% | 67.6% / 75.3% | 86.3% / 83.8% | 7.0% / 16.7% | 0.24% | 67.3% / 59.7% |
| **双通道改进版（`entity_scoped_hybrid_rerank`）** | **85.8%** | **69.2% / 76.6%** | **92.2% / 89.2%** | **6.3% / 15.1%** | **0.00%** | **67.6% / 60.7%** |

> 完整统计与 Paired Bootstrap 检验见 [docs/evaluation_findings.md](docs/evaluation_findings.md) 及落盘文件 [multimetric_zero_judge_eval.json](results/phase5_in_corpus_rerank/2026-12-02_475_in_corpus_deepseek_v4flash/multimetric_zero_judge_eval.json)。

---

## 四、强基线翻车 → 双通道修复：核心对比案例

以下 4 例全部直接抽取自 475 题同库实测落盘结果（完整案例集见 [docs/case_studies.md](docs/case_studies.md)），直观对应上述三类痛点：

| 案例与对应痛点 | 问题与标准答案 | 工业强基线（`standard_hybrid_rerank`） | 双通道改进版（`entity_scoped_hybrid_rerank`） | 零裁判指标对比 |
|---|---|---|---|---|
| **`selfbuilt_banking_006`**<br>痛点：重排主体失明导致**权责方向反转** | **问**：庚公司违约时中行银行是否承担信用风险？<br>**答**：不承担。中行银行仅作为受托人，信用风险由丁公司自行承担。 | 庚公司违约时，**中国银行**作为债权人**承担信用风险**，而非担保人。 | 中行银行作为委托贷款受托方**不承担信用风险**，庚公司违约的信用风险由委托人**丁公司**承担。 | Top-1：未命中 → **救回**<br>极性：错 → **对**<br>Entity-F1：`0.00 → 0.80`<br>语义分：`0.734 → 0.868` |
| **`fr2kg_guarantee_cn013`**<br>痛点：3 个主体全答串，**反证 Char-F1 假高分** | **问**：如果丁公司违约，工商银行可以向谁主张债权？<br>**答**：工商银行可以向丁公司和壬公司主张债权，壬公司承担一般保证责任。 | 工商银行可以向**乙公司**主张债权，并请求一般保证人**戊公司**和**甲公司**承担补充责任。 | 工商银行可以向**丁公司**主张债权，并在强制执行丁公司财产仍不能履行债务后要求一般保证人**壬公司**承担保证责任。 | Top-1：未命中 → **救回**<br>串台：3 个 → **0 个**<br>Entity-F1：`0.29 → 1.00`<br>*(Char-F1 失真：`0.77 → 0.72`)* |
| **`selfbuilt_banking_013`**<br>痛点：目标合同被挤出 Top-5，诱发**误拒答** | **问**：庚公司违约时工行银行是否承担信用风险？<br>**答**：不承担。工行银行仅作为受托人，信用风险由壬公司自行承担。 | ……取决于其是否为该笔贷款的担保权人，而**所给条款未涉及工行银行**。 | 工行银行作为委托贷款受托方**不承担信用风险**，庚公司违约的信用风险由委托人**壬公司**承担。 | Top-1：未命中 → **救回**<br>极性：拒答 → **对**<br>Entity-F1：`0.50 → 0.80`<br>语义分：`0.830 → 0.893` |
| **`fr2kg_leasing_cn016`**<br>痛点：跨合同**长企业名张冠李戴** | **问**：租赁期满后，己公司有什么选择？<br>**答**：己公司可以选择留购、续租或退还租赁物给出租人乙。 | 租赁期满后，**苏州工业园区精密机械有限公司**可选择留购、续租或退还租赁物。 | 租赁期满后，**己公司**可选择留购、续租或退还租赁物。 | 串台：1 个 → **0 个**<br>Entity-F1：`0.00 → 1.00`<br>语义分：`0.825 → 0.922` |

---

## 五、沉淀给金融 AI / Agent 的 4 条选型结论

1. **元数据硬隔离优先于盲目堆复杂重排或大图扩散**：通用交叉重排器在相似合同密集库中存在“主体失明”，先用业务元数据（主体、语种；生产环境进一步下沉至**合同号 `contract_id` + 生效日期**）收窄候选池，比单纯换更重的检索模型更直接有效。
2. **当事人合同事实与行业通用规则需要双通道互补**：单走全局语义易串台，单走主体过滤易因短条款省略通则而误拒答；按主体通道 Top-3 置前 + 规则通道 Top-2 补位，在不增 Token 预算下兼顾准确性与召回完整性。
3. **用确定性业务红线替代单一字面分与黑盒模型裁判**：金融 RAG 上线验收应解耦为“检索硬指标（`Recall@K / MRR`）+ 生成硬断言（`Entity-F1`、是非极性一致率、跨主体串台率、语言漂移率）+ 语义分 + 小样本人工抽检”，避免 `Char-F1` 放过主体错位或黑盒裁判失真。
4. **先治数据与分流，再调复杂架构**：对无具名主体的普通监管/指标题采用低成本规则前置分流，避免重链路误伤简单问答；同时将规则质检前置到数据入库入口（本项目审计剔除 12.2% 坏题）。

---

## 六、前序闭卷消融：为什么不盲目上 GraphRAG

在进入 1,000 条同库升级前，项目先在 **541 题闭卷设定**（跨 DeepSeek / Qwen / Gemma 三家模型 × 15 套策略）验证了复杂图谱的副作用：通用图谱检索（`HyperGraphRAG`）因跨合同扩散在三家模型上均将权责答反率推高至 **28%–29%**；全量重型角色图（`ours`）则会严重拖累普通监管题（Non-Role F1 跌至 `0.5561`），反而砍掉冗余字段的极简静态角色（`ours_static_role`）与规则前置意图路由（`ours_routed`）最稳健。

<details>
<summary>展开查看 Phase 4 闭卷 15 策略消融与跨三家族实测图表</summary>

<p align="center">
  <img src="assets/fig1_strategy_comparison.png" width="94%" alt="Phase 4 闭卷方案对比：极简角色与意图路由优于全量重型结构">
</p>

<p align="center">
  <img src="assets/fig2_cross_family_confusion.png" width="92%" alt="跨 DeepSeek、Qwen、Gemma 三家模型权责方向答反率对比">
</p>

完整 14 方法明细与 Paired Bootstrap 检验见 [docs/evaluation_findings.md](docs/evaluation_findings.md)。

</details>

---

## 七、目录结构与 1 分钟离线验货

```text
FinRoleRAG/
├── finrolerag/                  # 主工程包（Protocol + Registry 可插拔分层）
│   ├── config/                  # 多供应商动态配置（DeepSeek / SiliconFlow 等）与代理绕过
│   ├── llm/                     # OpenAI-compatible 异步客户端、重试回退与 RPM 限速器
│   ├── query/                   # 意图路由器、双语 BM25+向量 RRF 混合库（HybridChunkStore）与重排器
│   ├── methods/                 # 17 套已注册检索与消融策略（含 standard_hybrid_rerank 等）
│   ├── eval/                    # 评分器注册中心（char_f1 / semantic / llm_judge）
│   ├── agents/                  # 数据治理 Agent（verify / diversity_check / llm_enhance）
│   ├── pipeline/                # 并发评测执行器与答案后处理
│   └── tracking/                # 实验元数据追踪与断点续跑
├── scripts/
│   ├── run_in_corpus_bench.py   # 1,000 条同库强基线诊断与双通道主体隔离重排对比入口
│   ├── run_eval.py              # 统一闭卷/开卷评测入口（支持 --corpus-v2 / hybrid_bench）
│   ├── build_chunk_corpus_v2.py # Chunk Corpus v2 构建脚本（490 原条款 + 510 CUAD/ContractNLI）
│   ├── embed_chunk_corpus_v2.py # Chunk Corpus v2 向量化脚本（SiliconFlow BGE-M3）
│   ├── demo_offline_report.py   # 零 API 成本一键离线验货脚本
│   └── analysis/                # 零裁判多维评测（score_in_corpus_multimetric.py / deterministic_eval.py）、图表与审计脚本
├── data/                        # 160 种子集、541 全集、475 净化集、1,000 条 Chunk Corpus v2 与 331 条角色超边
├── results/                     # Phase 4 闭卷落盘数据 & Phase 5 1,000 条同库多维验收报告
├── assets/                      # README 机制图与实测对比图（fig1–fig4）
├── docs/                        # 架构设计、完整评测报告、金融案例集、运行指南与文献索引
└── tests/                       # 42 项零成本离线单元测试（含零泄漏、双语 BM25/RRF 与 Mock 重排校验）
```

克隆仓库后**无需配置任何 API Key**，即可直接跑通全部 42 项离线单元测试、数据规则质检与落盘结果复算：

```bash
pip install -e ".[dev]"
pytest tests/ -q
python scripts/demo_offline_report.py
python -m finrolerag.agents --mode check --input-dir data/mini_finrole_eval_cleaned
```

如需配置 API Key 复现 1,000 条同库双通道实验与多维评测，请查看 [docs/run_guide.md](docs/run_guide.md)。

---

## 已知边界与生产演进

- **当前边界**：双通道目前按公司/银行名称做前置过滤，当同一家公司在库内跨多份合同身兼不同角色（如同时作为合同 A 出租人与合同 B 承租人）时，同主体子集内仍会残余约 15% 跨合同串台；另外原型脚本中通道 A 与通道 B 分别请求了一次 Rerank 接口。
- **生产演进**：上线企业金融知识库时，将前置过滤键从“主体名”下沉至**合同编号 / 授信批次号（`contract_id`）+ 生效日期 + 权限 ACL**，并把双通道候选池去重合并为**单次 Rerank 请求**（重排延迟与成本减半）。

> 演进说明：本仓库由早期原型 `RoleAware-HyperGraphRAG`（已归档）独立重构演进而来。相关架构与参考资料见 [docs/architecture.md](docs/architecture.md) · [docs/references.md](docs/references.md)。

## License

[MIT](LICENSE)
