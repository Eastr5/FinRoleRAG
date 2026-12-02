<div align="center">

# FinRoleRAG

**金融业务场景 RAG 落地探索与避坑实践**

![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)
![Tests 42 Passed](https://img.shields.io/badge/Offline%20Tests-42%20passed-0F766E?style=flat-square)
![License MIT](https://img.shields.io/badge/License-MIT-64748B?style=flat-square)

[业务痛点](#一金融问答里rag-到底会踩哪些坑) ·
[探索与解法](#二我的-rag-探索路径与解决方案) ·
[可视化实测](#三核心方案可视化对比) ·
[业务选型原则](#四沉淀给金融-ai--agent-业务的-4-条选型原则) ·
[系统架构与目录](#五系统架构与目录导览) ·
[1 分钟离线验货](#六1-分钟零成本离线验货)

</div>

---

围绕**担保、保理、信用证、融资租赁及金融监管问答**等高风险业务场景，本项目完整走通了一套从 **普通向量 RAG → 图谱/超图检索（GraphRAG / HyperGraphRAG）→ 业务角色结构化检索 → 意图路由分流 → 业务风控质检** 的 RAG 实践探索。

关注的核心不是“把知识库接上大模型跑通 Demo”，而是解决金融 RAG 落地时最致命的三类业务问题：**相似合同串台导致权责说反、复杂检索拖累普通指标问答、常规字面打分漏检高风险错误**，并沉淀出一套低成本、可复用的架构选型与验收闭环。

---

## 一、金融问答里，RAG 到底会踩哪些坑？

在信贷审批、合同审查、保理风控等场景中，不同客户的合同条款高度相似。直接套用通用 RAG 或图谱检索，实测会反复暴露三类高危业务故障（以下均为项目真实落盘案例，完整 5 例见 [docs/case_studies.md](docs/case_studies.md)）：

| 失败类型 | 真实金融案例 | 翻车表现 | 业务风险 |
|---|---|---|---|
| **跨合同串台，权责说反** | `fr2kg_banking_cn012`<br>信用证独立付款 | 通用图检索把别家合同里的“丙公司”拉进上下文，模型直接给出相反结论（答反但字面 F1 仍高达 **0.575**） | 信贷/保理权责认定完全错误，且传统字面打分完全漏检 |
| **实体张冠李戴** | `fr2kg_guarantee_cn016`<br>保证代偿追偿 | 原合同为中信银行，通用图检索扩散出无关担保，回答凭空拼出“取得招商银行对辛公司及丁公司的连带保证债权” | 合同主体污染，法务合规场景不可接受 |
| **策略一刀切误伤简单题** | `omnieval_multihop_011`<br>平安保险偿付能力标准 | 强行全量走重型角色图谱后，把监管指标题答成了“作为债务人向债券持有人还本付息”；在亚投行数据题上直接误拒答 | 破坏基础问答体验，拉高误拒答率与推理延迟 |

---

## 二、我的 RAG 探索路径与解决方案

针对上述痛点，项目搭建了一套可插拔的金融 RAG 评测与实验底座，围绕**检索选型、路由分流、业务质检、数据治理**四个环节逐一求解：

1. **检索做减法（从“堆复杂图谱”转向“极简精准召回”）**
   - 实现并对比了无检索基线、普通向量 RAG、通用超图检索（`HyperGraphRAG`）、全量重型角色图谱、结构感知重排（参考 `HyperGraphPro`）到精简静态角色等 **15 套策略**，跨 **DeepSeek、Qwen、Gemma** 三家模型做共享语料库闭卷实测。
   - **取舍结论**：复杂图扩散在相似合同密集的金融库里会持续引入串台干扰，三家模型上 `HyperGraphRAG` 的权责答反率均飙升至 **28%–29%**；砍掉冗余图遍历和复杂结构字段、仅保留精简实体与静态角色约束（`ours_static_role`）后效果最稳，同时显著降低上下文 token 成本。
2. **意图路由分流（解决策略一刀切副作用）**
   - 在检索前引入轻量两段式路由器（[finrolerag/query/router.py](finrolerag/query/router.py)）：**金融业务词典规则前置（零延迟、零模型成本）+ 边界问题模型兜底**。
   - 自动将“监管指标/普通事实题”分流至轻量路径、仅对“多方权责合同题”启用角色增强，非角色题 F1 从 `0.5561` 恢复至 `0.6221`，异常拒答消失。
3. **业务方向质检裁判（替代易失真的字面打分）**
   - 去掉早期直接塞入参考段落的“开卷送分”设定，改用共享语料库闭卷检索；搭建面向业务红线的方向质检裁判（[scripts/analysis/role_confusion_judge.py](scripts/analysis/role_confusion_judge.py)），专门核验主客体与权责方向有没有说反，并用 DeepSeek 与 Qwen 两家独立模型交叉复核（一致率 **94.9%**）。
4. **规则优先的数据质检 Agent（先治数据再验收）**
   - 搭建 `verify → diversity_check → llm_enhance（默认 dry-run）` 数据治理流水线（`finrolerag/agents/`），结合 [scripts/analysis/golden_screen.py](scripts/analysis/golden_screen.py) 筛查并清除约 **12.2%（66/541 题）** 存在法理错误的模板脏题，在 **475 题净化集**上复核核心结论（偏差 $\le 2\%$）。

---

## 三、核心方案可视化对比

### 1. 综合表现 vs 非角色题副作用（DeepSeek-V4-pro，541 题闭卷）

<p align="center">
  <img src="assets/fig1_strategy_comparison.png" width="96%" alt="FinRoleRAG 闭卷方案对比：极简角色与意图路由显著优于全量重型结构">
</p>

### 2. 跨三家模型权责方向答反率对比（越低越好）

<p align="center">
  <img src="assets/fig2_cross_family_confusion.png" width="94%" alt="跨 DeepSeek、Qwen、Gemma 三家模型权责方向答反率对比">
</p>

> 完整 14 方法明细、Paired Bootstrap 显著性检验（2000 次重采样）与多档推理模型交互对照见 [docs/evaluation_findings.md](docs/evaluation_findings.md)。

| 代表方案 | 综合表现（DeepSeek F1） | 普通指标题（Non-Role） | 权责答反率（DeepSeek / Qwen / Gemma） | 业务选型结论 |
|---|---:|---:|---|---|
| 无检索基线（`naive`） | 0.5860 | 0.6284 | 15.7% / 12.8% / 11.0% | 纯靠模型常识，无法覆盖具体合同条款 |
| 普通向量 RAG（`standard`） | 0.6070 | 0.6223 | — | 稳健基线，明显好于盲目上重型图谱 |
| 通用图谱检索（`hypergraphrag`） | 0.5999 | 0.6213 | **29.3% / 28.9% / 28.3%** | 易跨合同串台，三家模型答反率均最高 |
| 全量重型角色图（`ours`） | 0.5893 | **0.5561** | 25.1% / 16.9% / 12.4% | 过度结构化，拖累普通题且延迟成本高 |
| **极简角色检索（`ours_static_role`）** | **0.6255** | **0.6468** | **13.8%** / 17.5% / 13.6% | 做减法后最稳，显著优于重型图谱与基线 |
| **意图路由分流（`ours_routed`）** | **0.6185** | **0.6221** | — | 按问题类型分流，兼顾合同题与普通题 |

---

## 四、沉淀给金融 AI / Agent 业务的 4 条选型原则

1. **业务元数据隔离优先于复杂图谱**：信贷、合同与合规场景里，把“合同编号 / 客户主体 / 业务批次”的元数据过滤做好，远比上跨文档图扩散更有效，能从源头避免实体串台。
2. **按问题类型做分流，拒绝一套检索打天下**：用低成本规则路由先区分“常规指标/政策查询”与“多方权责关系查询”，复杂链路按需触发，既控成本又防止误伤简单问答。
3. **评测指标必须对齐业务红线**：金融问答不能只看字面重合度，需要针对“权责主体、金额口径、触发条件”这类高风险点建专项质检裁判，并在版本迭代时做回归拦截。
4. **先治数据再调方案**：把规则质检和坏样本审计前置到流水线入口，避免 10%+ 的脏标注误导架构选型判断。

---

## 五、系统架构与目录导览

```mermaid
flowchart LR
    Q["金融业务问题"] --> R["意图分流路由 (规则词典前置 + LLM 兜底)"]
    R -->|监管指标/普通事实| Base["轻量基础检索路径"]
    R -->|多方权责/合同条款| Role["精简角色检索路径 (可插拔 15 套策略)"]
    KB[("共享金融语料库 + 角色超边/关系图")] --> Base
    KB --> Role
    Base --> Gen["多模型路由调用 (DeepSeek / Qwen / Gemma)"]
    Role --> Gen
    Gen --> QA["双轨质量验收 (常规指标 + 业务方向质检裁判)"]
    Agent["数据治理 Agent (规则质检 / 多样性 / 保守增强)"] -.前置清洗.-> KB
```

```text
FinRoleRAG/
├── finrolerag/                  # 主工程包（Protocol + Registry 可插拔分层）
│   ├── config/                  # 多供应商环境变量配置、代理自动绕过与路径管理
│   ├── llm/                     # OpenAI-compatible 异步客户端、重试回退与 RPM 限速器
│   ├── query/                   # 意图分流路由、双语 BM25+向量 RRF 混合库与 Cross-Encoder 重排
│   ├── methods/                 # 17 套已注册检索与消融策略（含 hybrid_rerank 与 ours/*）
│   ├── eval/                    # 评分器注册中心（char_f1 / llm_judge / semantic）
│   ├── agents/                  # 数据治理 Agent（verify / diversity_check / llm_enhance）
│   ├── pipeline/                # 并发评测执行器与答案后处理
│   └── tracking/                # 实验追踪（manifest / state / checkpoints 断点续跑）
├── scripts/
│   ├── demo_offline_report.py   # 零 API 成本一键离线验货脚本
│   ├── run_eval.py              # 统一闭卷/开卷评测入口（支持 --corpus-v2 / hybrid_bench）
│   ├── run_pipeline.py          # 阶段编排入口
│   ├── build_chunk_corpus_v2.py # Chunk Corpus v2 构建脚本（490 原语料 + 510 真实商业条款）
│   ├── embed_chunk_corpus_v2.py # Chunk Corpus v2 向量化脚本（SiliconFlow BGE-M3）
│   └── analysis/                # 显著性检验、方向质检裁判、Golden 数据审计
├── data/                        # 541 题全集、475 题净化集、1,000 条 Chunk v2 与 331 条角色超边
├── results/phase4_closedbook/   # 闭卷主实验逐题结果、跨三家族方向标签与数据审计记录
├── assets/                      # README 可视化实测图表
├── docs/                        # 架构设计、完整评测数据、金融案例集、运行指南与文献索引
└── tests/                       # 42 项零成本离线单元测试
```

---

## 六、1 分钟零成本离线验货

克隆仓库后**无需配置任何 API Key**，即可直接跑通全部 42 项单元测试、数据规则质检，并基于落盘数据现场复算上述全部指标与真实案例：

```bash
pip install -e ".[dev]"
pytest tests/ -q
python scripts/demo_offline_report.py
python -m finrolerag.agents --mode check --input-dir data/mini_finrole_eval_cleaned
```

如需配置 API Key 复现完整在线闭卷评测与方向质检，请查看 [docs/run_guide.md](docs/run_guide.md)。

---

## 已知边界与后续方向

- **当前边界**：离线闭卷设定排除了本题单段原文，放大了跨合同串台现象；方向裁判已完成 DeepSeek 与 Qwen 双模型交叉复核（94.9% 一致），尚未引入业务法务做人工双盲抽检。
- **后续演进**：接入“目标合同在库 + 大量同类型干扰合同并存”的同库压测场景，进一步验证**合同/客户级元数据硬隔离 + 极简角色召回 + 业务规则校验**的组合防错效果。

> 演进说明：本仓库由早期原型 `RoleAware-HyperGraphRAG`（已归档）独立重构演进而来。相关架构与参考资料见 [docs/architecture.md](docs/architecture.md) · [docs/references.md](docs/references.md)。

## License

[MIT](LICENSE)
