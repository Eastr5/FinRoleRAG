# FinRoleRAG

面向金融多主体业务场景（担保、保理、信用证、融资租赁与商事合同）的 RAG 架构评测与角色混淆诊断实践。

## 背景与问题定义

在信贷审批、合同合规审查、保理与担保风控等金融问答中，高风险错误往往不是“完全不知道事实”，而是**主客体权责方向答反**——例如把担保人代偿后的追偿主体说反、把信用证受益人串成其他合同主体，或在触发条件变化时混淆责任归属。本项目将这类错误统称为 **Role Confusion（角色混淆）**。

直觉上，引入图谱/超图结构化检索（如 `HyperGraphRAG` 或显式角色超边）应当能缓解多主体混淆。本项目搭建了一套覆盖 **15 种检索与路由策略、闭卷公平评测、方向敏感 LLM-as-Judge 与自动数据审计 Agent** 的可复现评测体系，对这一直觉做了跨三个模型家族的系统检验，结果得到一组反直觉但对金融 RAG / Agent 落地极具参考价值的结论。

## 核心发现

### 1. 闭卷主实验：重型结构净负，极简角色与按需路由更稳

早期开卷评测将含答案的 `context` 直接传给模型，导致无检索 `naive` 在非角色题上虚高（F1 由开卷 0.8284 降至闭卷 0.6284）。改造为共享语料库闭卷检索（答题时排除本题 `context`，强制所有检索方法从共享库召回）后，在 `DeepSeek-V4-pro`（关闭推理，541 题 × 14 方法，0 报错）上的结果如下：

| 排名 | 方法 | 说明 | Overall F1 | Role-Sens F1 | Non-Role F1 |
|---:|---|---|---:|---:|---:|
| 1 | `ours_static_role` | 极简实体+静态角色检索 | **0.6255** | **0.6234** | 0.6468 |
| 2 | `ours_no_role` | 消融：去除角色匹配字段 | 0.6237 | 0.6207 | **0.6536** |
| 4 | `ours_routed` | Query Router 按需启用角色检索 | 0.6185 | 0.6181 | 0.6221 |
| 5 | `standard` | 标准向量/关键词 RAG | 0.6070 | 0.6054 | 0.6223 |
| 8 | `hypergraphrag` | 通用超图检索基线 | 0.5999 | 0.5977 | 0.6213 |
| 12 | `ours` (full) | 全量重型角色超图（角色+动作+条件+转换+图遍历） | 0.5893 | 0.5927 | 0.5561 |
| 13 | `naive` | 无检索盲答（参数知识零点） | 0.5860 | 0.5817 | 0.6284 |
| 14 | `ours_directional` | 显式注入方向编码的重型检索 | 0.5799 | 0.5860 | 0.5203 |

Paired Bootstrap 显著性检验（2000 次重采样，95% CI）：
- `ours_static_role` vs `naive`：`+0.0395`，CI `[+0.0268, +0.0525]`（$p < 0.001$，显著）
- `ours_static_role` vs `hypergraphrag`：`+0.0257`，CI `[+0.0113, +0.0401]`（$p < 0.001$，显著）
- `ours_static_role` vs `ours (full)`：`+0.0362`，CI `[+0.0253, +0.0470]`（$p < 0.001$，显著）
- `ours_routed` vs `ours (full)`：`+0.0292`，CI `[+0.0175, +0.0409]`（$p < 0.001$，显著）
- `ours (full)` vs `naive`：`+0.0033`，CI `[-0.0109, +0.0182]`（$p = 0.657$，不显著）

在非角色事实题（OmniEval）上，全量重型角色检索 `ours (full)` F1 跌至 `0.5561`，显著差于按需路由 `ours_routed`（`0.6221`）和无检索 `naive`（`0.6284`），印证了 **Over-roleification（过度角色化副作用）**。

### 2. 方向敏感诊断：结构化图检索不仅没修好，反而加剧角色混淆

字符级 F1 对主客体方向失明（例如“担保人向贷款人代偿”与反向表述字符高度重叠）。本项目构建了基于原始背景事实（context-grounded）的方向敏感 LLM-as-Judge（输出 `correct / confused / unclear`），在 491 道含角色方向标注的题目上跨三个模型家族复现，同时在剔除 66 道坏 golden 后的 425 题净化子集上复核：

| 方法 | DeepSeek 混淆率（全/净） | Qwen 混淆率（全/净） | Gemma 混淆率（全/净） |
|---|---:|---:|---:|
| `naive`（无检索基线） | 15.7% / 15.3% | **12.8% / 13.9%** | **11.0% / 11.1%** |
| `ours_static_role`（极简静态角色） | **13.8% / 12.9%** | 17.5% / 17.4% | 13.6% / 14.1% |
| `ours`（全量角色超图） | 25.1% / 22.8% | 16.9% / 16.5% | 12.4% / 12.5% |
| `ours_directional`（显式方向编码） | 23.6% / 22.4% | 19.1% / 19.1% | 12.0% / 12.9% |
| `hypergraphrag`（通用图检索） | 29.3% / 30.8% | 28.9% / 30.6% | 28.3% / 28.2% |

- **跨家族一致性**：在 DeepSeek、Qwen、Gemma 三个独立家族上，通用图检索 `hypergraphrag` 均将角色混淆率推高至 ~28–31%；即使进一步引入受 `HyperGraphPro` 启发的结构感知重排（`ours_structure_aware`），在 DeepSeek 上混淆率仍达 20%。
- **跨模型裁判验证**：针对同一批 491 题答案，独立使用 `DeepSeek-V4-pro` 与 `Qwen-Plus` 作为裁判（`confused` 二分类），一致率达 **94.9%**，Cohen's $\kappa = 0.78$（Substantial），排除了单一家族裁判自偏。
- **分布差异**：角色混淆在英文明示合同（CUAD，~6–7%）上较轻，高度集中于中文金融多主体关系（FR2KG ~19%，自建担保/保理/租赁 ~24%），且在开启推理模式（`DEEPSEEK_THINKING=enabled`）后仍剩余约 12%，说明单靠模型推理难以彻底消除。

## 真实案例节选

以下是闭卷主实验中直接落盘的 3 个真实失败案例（更多案例见 [docs/case_studies.md](docs/case_studies.md)）：

1. **信用证独立付款（`fr2kg_banking_cn012`）——图检索张冠李戴且 char-F1 失明**
   - 问题：信用证项下壬公司违约时中国银行是否仍需向己公司付款？（背景：中国银行根据壬公司申请开具信用证，受益人为己公司）
   - `hypergraphrag`（**判 confused，但 F1=0.575**）：*“不，信用证关系独立于担保关系，中国银行仅对受益人丙公司承担付款责任，与壬公司违约及己公司无关。”*（图检索拉入了其他合同中的“丙公司”，导致结论直接答反，但词面 F1 仍高达 0.575）
   - `ours_static_role`（**判 correct，F1=0.605**）：*“中国银行在信用证项下承担独立付款责任，即使壬公司违约，仍需向己公司付款。”*

2. **保证代偿追偿（`fr2kg_guarantee_cn016`）——跨合同实体串台**
   - 问题：己公司代辛公司清偿后取得什么权利？（背景：己公司为辛公司向中信银行提供担保）
   - `hypergraphrag`（**判 confused，F1=0.551**）：*“己公司代辛公司清偿后，可向辛公司追偿，并取得招商银行对辛公司及丁公司的连带保证债权。”*（串入了图谱里另一笔无关担保的“招商银行”与“丁公司”）
   - `ours_static_role`（**判 correct，F1=0.689**）：*“己公司代辛公司清偿后取得代位权，可在清偿范围内向主债务人辛公司追偿。”*

3. **保险偿付能力指标（`omnieval_multihop_011`）——非角色题上的 Over-roleification**
   - 问题：中国平安保险（集团）股份有限公司偿付能力的最低标准是什么？
   - `ours (full)`（**F1=0.417**）：*“中国平安保险（集团）股份有限公司作为债务人，在债券到期时有义务向债券持有人偿还本金并支付利息。”*（重型角色结构把监管指标题强行套进债务人角色模板，完全答偏）
   - `ours_routed`（**F1=0.817**）：经 Query Router 识别为普通事实题后绕开重型角色结构，准确输出核心/综合偿付能力充足率标准。

## 对金融 RAG / 金融 Agent 落地的工程启示

1. **检索选型遵循“精准最小化 + 实体隔离”，谨慎默认上重型图检索**：金融知识库中不同合同、不同授信主体的条款往往高度相似，通用图扩散很容易引入“实体或关系相似但主客体不同”的噪声，导致模型串台。优先做好合同/主体维度的元数据过滤与精准最小上下文召回，比堆叠复杂超图结构收益更稳。
2. **控制流优先做 Query Routing，而不是把单一检索链路当默认底座**：区分“权责关系查询”与“监管指标/通用事实查询”，对非角色题直接走轻量路径，避免过度结构化带来的副作用与拒答率上升。
3. **高风险金融问答必须建立业务方向敏感的 Eval 防线**：词面重合指标（F1 / BLEU / ROUGE）会掩盖致命的权责方向反转；上线前应使用贴合金融法理的 context-grounded LLM-as-Judge 做专项回归，并配合跨模型裁判校验防止自偏。
4. **数据治理前置规则校验，LLM 增强保持保守与可审计**：本项目将数据集质检拆成规则优先的 Agent 流水线（`verify` → `diversity_check` → 默认 `dry_run` 的 `llm_enhance`），先用零成本规则与自动审计暴露约 12% 的模板坏样本，再在净化集上复核结论稳定性。

## 系统架构

源码位于 `finrolerag/`，遵循 **职责分层 + Protocol + Registry** 设计：新增一种检索方法只需新增一个模块并调用 `register_method(...)`，无需修改编排和评测脚本。

```mermaid
flowchart LR
    Q["金融问题 Query"] --> R["Query Router (关键词 + LLM 兜底)"]
    R -->|普通事实/指标题| Base["基础路径 (naive / standard / hypergraphrag)"]
    R -->|多主体角色题| Role["角色检索注册表 (ours_static_role / routed / directional / structure_aware)"]
    Corpus[("共享语料库 + 331 条角色超边 + 115 节点角色图")] --> Base
    Corpus --> Role
    Base --> LLM["LLM Client (多供应商路由 + RPM 限速 + 代理绕过)"]
    Role --> LLM
    LLM --> Eval["双轨评测 (Char-F1 + Context-Grounded 方向 Judge + Paired Bootstrap)"]
    Agents["数据质检 Agent (verify / diversity_check / llm_enhance)"] -.审计与净化.-> Corpus
```

目录概览：
- `finrolerag/methods/`：15 种已注册检索与生成方法（含 6 项消融与结构感知重排）
- `finrolerag/query/`：查询路由器（`router.py`）、查询分解与重排组件
- `finrolerag/eval/`：评分器注册中心（`char_f1` / `llm_judge` / `semantic`）
- `finrolerag/agents/`：数据质检、多样性检查与保守增强 Agent 流水线
- `finrolerag/llm/` & `finrolerag/config/`：OpenAI-compatible 多供应商自动路由、RPM 限速器与直连代理绕过
- `scripts/demo_offline_report.py`：零 API 成本离线复现与验货脚本
- `scripts/run_eval.py` & `scripts/run_pipeline.py`：统一闭卷/开卷评测与断点续跑入口
- `scripts/analysis/`：显著性检验、方向混淆 Judge、Golden 自动审计、Oracle Router 上界与失败归类
- `data/`：541 题闭卷集（`mini_finrole_eval_enhanced`）、475 题审计净化集（`mini_finrole_eval_cleaned`）与预构建角色超边/角色图
- `results/phase4_closedbook/`：主实验逐题结果、跨模型方向标签、裁判一致性标签与数据审计记录

详细工程设计与实验文档见：[架构说明](docs/architecture.md) · [完整评测发现](docs/evaluation_findings.md) · [金融案例集](docs/case_studies.md) · [运行指南](docs/run_guide.md) · [参考文献索引](docs/references.md)。

## 快速开始

### 1. 零成本离线验货（无需 API Key）

克隆仓库后可直接安装依赖、运行 33 个离线单元测试，并基于仓库内落盘结果现场重算 README 中的全部显著性与跨模型指标：

```bash
pip install -e ".[dev]"
pytest tests/ -q
python scripts/demo_offline_report.py
```

也可以零成本运行数据集规则质检 Agent：

```bash
python -m finrolerag.agents --mode check --input-dir data/mini_finrole_eval_cleaned
```

### 2. 在线评测复现（需配置 API Key）

复制环境变量模板并填写对应密钥：

```bash
cp .env.example .env
# 在 .env 中填入 DEEPSEEK_API_KEY / DASHSCOPE_API_KEY 等变量
```

运行闭卷评测与方向混淆诊断：

```bash
# 1) 如需首次构建共享语料库 embedding
python scripts/build/build_shared_corpus.py

# 2) 运行闭卷对比评测（示例：前 30 题冒烟）
python scripts/run_eval.py --setting closed-book --methods baselines --dataset all \
  --preferred-model deepseek-v4-pro --max-questions 30

# 3) 对输出结果运行方向敏感 Judge
python scripts/analysis/role_confusion_judge.py <results_json> --judge-model deepseek-v4-pro

# 4) 重算 Paired Bootstrap 显著性检验
python scripts/analysis/analyze_significance.py results/phase4_closedbook/2026-06-13_541_all_deepseek_v4pro
```

## 诚实边界与已知局限

1. **数据集模板噪声与净化边界**：541 题扩展集中有 391 题早期由模板槽位生成，经 [scripts/analysis/golden_screen.py](scripts/analysis/golden_screen.py) 审计发现约 12.2%（66 题）存在 golden 答案角色错误。虽然已在剔除坏样本后的 475 题净化集（425 题方向子集）上验证了核心方向结论偏差 $\le 2\%$，但本数据集定位为**诊断集**，不等同于人工全量精标的行业标准 Benchmark。
2. **闭卷设定与线上生产库的差异**：闭卷评测排除了本题对应的单段 `context`（防开卷送分），使得各方法只能从语料库中的相关条款召回上下文；这与线上“目标文档已入库、但存在大量相似干扰文档”的检索形态不完全相同，因此结构方法的高混淆率由“跨合同实体串台真效应”与“闭卷上下文缺失放大”共同构成。
3. **裁判验证边界**：方向敏感 Judge 已完成跨模型一致性验证（DeepSeek vs Qwen，94.9%，$\kappa = 0.78$），但尚未进行独立人工双盲标注一致性（Human $\kappa$）检验。

## 演进说明

本仓库由早期原型 [Eastr5/RoleAware-HyperGraphRAG](https://github.com/Eastr5/RoleAware-HyperGraphRAG)（2026-06 初期基于原版 `HyperGraphRAG` 的 50 题探索性修改）完整重构演进而来。重构后脱离了对上游脚本的耦合，完成了模块化工程改造、闭卷协议修正、跨三家族方向混淆诊断与数据审计体系。

## License

[MIT](LICENSE)
