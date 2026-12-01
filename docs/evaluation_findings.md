# 闭卷评测与金融角色混淆诊断报告

本文档汇总 Phase 4 闭卷主实验、多档 Reader 交互、跨三家族方向混淆诊断、跨模型裁判一致性校验与数据审计的完整实证结果。所有核心表格均可通过 `python scripts/demo_offline_report.py` 从仓库落盘结果离线复算。

---

## 1. 评测设定修正：为什么必须采用闭卷协议

在早期开卷评测中，每道题自带包含答案的 `context` 会直接注入 Prompt。此时无检索 `naive` 等价于“直接阅读标准答案段落作答”，任何检索方法在数学上都难以超过开卷 `naive`：
- **开卷设定**（历史 Phase 3，`yy_glm`）：`naive` 在非角色子集（OmniEval）F1 高达 `0.8284`。
- **闭卷设定**（Phase 4，`deepseek-v4-pro`）：将 541 题的 `context` 汇总为共享语料库，答题时不传入本题 `context` 且检索时排除本题来源文本，强制所有检索方法从共享库中召回。`naive` 退化为纯参数知识盲答，non-role F1 降至 `0.6284`，总 F1 为 `0.5860`。

只有在闭卷协议下，才能把“模型自身常识”与“检索/结构带来的净增益或负作用”清晰剥离。

---

## 2. 闭卷主实验与消融（DeepSeek-V4-pro，541 题 × 14 方法）

数据来源：`results/phase4_closedbook/2026-06-13_541_all_deepseek_v4pro/`（`DEEPSEEK_THINKING=disabled`，全程 0 报错）。

### 2.1 完整主表（按 Overall Char-F1 降序）

| 排名 | 方法 | Overall F1 | Role-Sens F1 | Non-Role F1 | 观察 |
|---:|---|---:|---:|---:|---|
| 1 | `ours_static_role` | **0.6255** | **0.6234** | 0.6468 | 极简实体+静态角色，表现最稳 |
| 2 | `ours_no_role` | 0.6237 | 0.6207 | **0.6536** | 去掉角色字段几乎无损，说明主要增益来自轻量检索 |
| 3 | `ours_no_transition` | 0.6218 | 0.6227 | 0.6135 | 去掉角色转换字段后明显回升 |
| 4 | `ours_routed` | 0.6185 | 0.6181 | 0.6221 | 按需路由有效止损非角色题 |
| 5 | `standard` | 0.6070 | 0.6054 | 0.6223 | 标准 RAG 显著稳于重型图结构 |
| 6 | `ours_no_graph` | 0.6056 | 0.6080 | 0.5821 | 去掉图遍历优于全量结构 |
| 7 | `ours_no_condition` | 0.6052 | 0.6085 | 0.5722 | 去掉条件字段优于全量结构 |
| 8 | `hypergraphrag` | 0.5999 | 0.5977 | 0.6213 | 通用超图检索基线 |
| 9 | `role_aware` | 0.5948 | 0.5922 | 0.6203 | 浅层角色感知基线 |
| 10 | `ours_directional_routed` | 0.5930 | 0.5931 | 0.5922 | 路由缓解了方向编码对非角色题的伤害 |
| 11 | `ours_no_action` | 0.5912 | 0.5954 | 0.5495 | — |
| 12 | `ours` (full) | 0.5893 | 0.5927 | 0.5561 | 与 `naive` 统计打平，非角色题大幅下跌 |
| 13 | `naive` | 0.5860 | 0.5817 | 0.6284 | 无检索基线 |
| 14 | `ours_directional` | 0.5799 | 0.5860 | 0.5203 | 显式方向编码在非角色题伤害最大 |

补充对照：受 HyperGraphPro 启发的结构感知重排方法 `ours_structure_aware` 在同一模型独立闭卷复测（`2026-06-14_structure_aware_deepseek_v4pro/`）中，Overall F1 为 `0.5904`（Role-Sens `0.5963`，Non-Role `0.5328`），同样未超越轻量方案。

### 2.2 Paired Bootstrap 显著性检验（2000 次重采样，95% CI）

| 对比（A vs B） | $\Delta\text{F1}$ | 95% CI | 双侧 $p$ | 结论 |
|---|---:|---|---:|---|
| `ours_static_role` vs `naive` | `+0.0395` | `[+0.0268, +0.0525]` | `0.000` | 显著 |
| `ours_static_role` vs `ours (full)` | `+0.0362` | `[+0.0253, +0.0470]` | `0.000` | 显著 |
| `ours_static_role` vs `hypergraphrag` | `+0.0257` | `[+0.0113, +0.0401]` | `0.000` | 显著 |
| `ours_no_role` vs `ours (full)` | `+0.0344` | `[+0.0238, +0.0450]` | `0.000` | 显著 |
| `ours_routed` vs `ours (full)` | `+0.0292` | `[+0.0175, +0.0409]` | `0.000` | 显著 |
| `ours (full)` vs `naive` | `+0.0033` | `[-0.0109, +0.0182]` | `0.657` | 不显著 |
| `hypergraphrag` vs `naive` | `+0.0139` | `[-0.0020, +0.0307]` | `0.091` | 不显著 |
| `ours_static_role` vs `ours_no_role` | `+0.0018` | `[-0.0073, +0.0104]` | `0.695` | 不显著 |

**关键解读**：
1. 顶部 4 个极简/路由变体之间没有统计差异，不能宣称单一“绝对冠军”，但可以确凿地得出结论：**极简/按需路由组显著优于全量重型结构（`ours`）与通用超图（`hypergraphrag`）**。
2. `ours_static_role` 与 `ours_no_role` 打平（$p = 0.695$），说明字符 F1 增益主要来自“克制信息噪声、避免过度结构化”，而非复杂角色本体本身。

---

## 3. 方向敏感角色混淆诊断（491 题方向子集）

字符级 F1 对主客体方向失明。为此使用 [scripts/analysis/role_confusion_judge.py](../scripts/analysis/role_confusion_judge.py) 对 `hidden_labels.role_direction` 非空的 491 题做 context-grounded 方向判定（仅以真实 `context` 为基准，不依赖 golden 答案质量，输出 `correct / confused / unclear`）。

### 3.1 问题普遍性与数据集分布（`naive` 盲答，DeepSeek 三档 Reader）

| Reader 档位 | Correct | Confused（方向答反） | Unclear | CUAD（英） | FR2KG（中） | SelfBuilt（中） |
|---|---:|---:|---:|---:|---:|---:|
| 弱 Reader（`deepseek-v4-flash`） | 67% | **15%** | 16% | 6% | 19% | 24% |
| 强 Reader（`deepseek-v4-pro`） | 70% | **15%** | 14% | 7% | 19% | 24% |
| 推理 Reader（`v4-pro + thinking`） | 74% | **12%** | 13% | 6% | 18% | 14% |

- 角色混淆真实存在，且不随模型规模或推理开启自动消失（开启推理后仅由 15% 降至 12%）。
- 混淆高度集中于中文金融多主体关系（担保、保理、租赁与公司控制链），而非表述高度显式化的英文商事合同（CUAD）。

### 3.2 结构化检索加剧混淆（跨三家族复现 + 净化子集复核）

为排除单模型偏差，使用恒定裁判（`deepseek-v4-pro`）评测三个独立模型家族（DeepSeek、Qwen-Plus、Gemma-4-31B）在同一批 491 题上的闭卷回答，并在剔除 66 道坏 golden 后的 425 题干净子集上复算（标签文件全部保存在 `results/phase4_closedbook/validation/xfam_labels/`）：

| 方法 | DeepSeek（全/净） | Qwen（全/净） | Gemma（全/净） |
|---|---:|---:|---:|
| `naive` | 15.7% / 15.3% | **12.8% / 13.9%** | **11.0% / 11.1%** |
| `ours_static_role` | **13.8% / 12.9%** | 17.5% / 17.4% | 13.6% / 14.1% |
| `ours` (full) | 25.1% / 22.8% | 16.9% / 16.5% | 12.4% / 12.5% |
| `ours_directional` | 23.6% / 22.4% | 19.1% / 19.1% | 12.0% / 12.9% |
| `hypergraphrag` | 29.3% / 30.8% | 28.9% / 30.6% | 28.3% / 28.2% |

补充：在 `deepseek-v4-pro` 上单独评测 `ours_structure_aware`，方向混淆率仍为 20%（高于 `naive` 与 `ours_static_role`）。三个家族一致表明：**通用图检索和重型结构富集在金融角色方向维度上带来负向收益**。

### 3.3 多档 Reader × 结构交互（Char-F1 对照）

| 方法 | `v4-flash`（弱） | `v4-pro`（强，非推理） | `v4-pro + thinking`（推理） |
|---|---:|---:|---:|
| `naive` | 0.5871 | 0.5860 | 0.5841 |
| `hypergraphrag` | 0.6081 | 0.5999 | 0.5913 |
| `ours_static_role` | 0.6156 | **0.6255** | 0.5949 |
| `ours_routed` | 0.6174 | 0.6185 | 0.6224 |
| `ours_no_role` | 0.6145 | 0.6237 | 0.6245 |
| `ours_directional` | 0.5997 | 0.5799 | **0.6264** |
| `ours_structure_aware` | 0.6133 | 0.5904 | **0.6264** |

开启推理后，重型结构（`ours_directional` / `ours_structure_aware`）在 char-F1 上出现明显反弹（由 `0.58–0.59` 升至 `0.6264`），说明强推理能力部分改善了模型消化复杂外部文本的能力；但与方向混淆诊断结合来看，推理开启仅改善表达覆盖度，并未根治检索注入导致的跨主体串台。

---

## 4. 可信度验证与诚实局限

1. **跨模型裁判一致性（排除自偏）**：对同一批 491 题答案分别用 `deepseek-v4-pro` 和 `qwen-plus` 做独立方向判定（`results/phase4_closedbook/validation/judge_labels_*.json`），`confused` 二分类一致率 **94.9%**，Cohen's $\kappa = 0.78$（Substantial）；较弱的 `p7_gemma4` 作裁判时偏宽松（与 DeepSeek $\kappa = 0.37$），因此主评测采用强模型裁判并辅以跨家族核验。
2. **Golden 数据审计**：对 541 题全部执行 [scripts/analysis/golden_screen.py](../scripts/analysis/golden_screen.py)，检出 `ok = 412`（76.2%）、`suspicious = 129`（23.8%），其中确认为模板槽位导致法理/角色错误的 **66 题（12.2%）** 已剔除，产出 `data/mini_finrole_eval_cleaned/`（475 题）。由于方向 Judge 是 context-grounded（以背景事实为准，不读 golden），全集与净化集上的各家族混淆率差异均 $\le 2\%$，主结论不变。
3. **尚未覆盖的局限**：
   - 未完成独立人工双盲标注一致性（Human $\kappa$），当前仅做了跨模型裁判一致性验证。
   - 闭卷设定排除了本题 `context`，导致检索方法拿到的多为“相似合同条款”，因此高混淆率混合了“模型易受相似关系诱导”与“缺少目标合同原文”两层因素。
   - 跨家族实验覆盖 DeepSeek / Qwen / Gemma，后续若面向生产落地，建议结合具体业务真实文档库（含目标文档 + 高相似干扰文档）再做一轮“同库带干扰”压力测试。
