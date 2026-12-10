# 担保公告多主体多跳试点（2024）

验证三件事：真实担保公告能否作为检索语料；按业务场景出的题是否成立；现有检索链路在哪一跳出错。

## 数据

- 来源：巨潮资讯网 2024 年公告（经 AKShare `stock_zh_a_disclosure_report_cninfo` 检索“担保”）
- 第一批 8 家：海康威视、英科医疗、密尔克卫、四川长虹、南钢股份、阳光电源、华统股份、博世科
- 第二批 12 家（`work/companies_batch2.json`）：永和智控、公元股份、美年健康、科恒股份、中持股份、卓朗科技、亚邦股份、慈星股份、金龙汽车、杰瑞股份、星光农机、中集车辆
- 第三批 10 家（`work/companies_batch3.json`，作为同行业干扰）：天合光能、晶科能源、晶澳科技、隆基绿能、通威股份、爱旭股份、东方日升、阿特斯（光伏，对照阳光电源），蓝帆医疗、中红医疗（医用手套，对照英科医疗）
- 规模：第一批 166 份公告、1,322 段；三批合计 434 份公告、4,167 段（约 450 字/段，按句切分，相邻段重叠一句）。每次追加新批次后，之前的段落逐字不变、顺序不变，原有题目的证据段 ID 仍然有效
- 评测集：`work/guarantee_bench_v1.json`，184 道题（人工 28 道，两模型交叉核验后模板生成 156 道），每题记录每一跳的标准证据段、评分要点和角色字段，模板题附带来源事件的原文摘录

## 离线复查

```bash
python -X utf8 scripts/s16_bench.py work build
python -X utf8 scripts/s16_bench.py work report
python -X utf8 scripts/guarantee_scope.py work
python -X utf8 scripts/s9_role_eval.py work ../.. deepseek-v4-flash 3 --rescore --output work/runs/s9_rescore.json
python -X utf8 scripts/s16_bench.py work subjects
python -X utf8 scripts/s16_bench.py work independence
```

以上命令均可用仓库内的数据离线运行。`build` 由六份题源重建 184 题并校验来源公告。`report` 用轻量段落索引重评第 8 轮 2,760 条回答，更新报告和展示页。`guarantee_scope.py` 测量省略题首公司名后的路由。`s9_role_eval.py --rescore` 从原始模型输出检查第 2 轮协议，并将逐次判分写入单独文件。`subjects` 用题面标注核对规则与归档模型输出，逐题列出漏提及多提的主体。`independence` 输出数据切片的交集，以及按共享公告相连的题目分组。[复核结果](RESULTS.md#主体提取与验证集独立性) · [分组报告](work/bench_report.md) · [实验展示](H_architecture.html)

下表使用第 8 轮在 30 家公司库上保存的 Claude Haiku 5.5 回答，每题作答三次。H 在第 8 轮原评分中为 437/552。

| 全对（题·次） | A 基线 | D 限定公司与时间 | **H 锁定被担保方** | I（H + 全库 2 段） |
|---|---:|---:|---:|---:|
| 全部 184 题 | 318/552 | 419/552 | **459/552** | 448/552 |
| 跨公告 63 题 | 59/189 | 106/189 | **140/189** | 128/189 |
| 单公告 99 题 | 198/297 | 256/297 | 260/297 | 261/297 |

## 在原语料上运行新版检索

按冻结清单下载 PDF 可以保留全部 434 份公告及原始顺序。文本重建使用 `pdfplumber`（复查环境为 0.11.9）。前两批段数分别为 1,322、累计 2,576，全部切块后为 4,167 段。

```bash
python -X utf8 scripts/s2_download.py raw_pdf work/doc_meta.json --from-meta
python -X utf8 scripts/s3_extract_text.py raw_pdf work/doc_meta.json work/docs_text.json
python -X utf8 scripts/s5_chunk.py work/docs_text.json work/chunks.json
python -X utf8 scripts/s15_arch_compare.py work ../.. --bm25
python -X utf8 scripts/s15_arch_compare.py work ../.. claude-haiku-5-5 --answer 3 --variants A_base,H_party_cov,I_party_dual
```

`--bm25` 在本机按词项排序，输出整链召回，缓存写入 `work/runs/bm25-*/`。最后一条调用嵌入、重排和 Reader 服务。新版 H 对单笔业务保留同一公告内多个高排名段落，对跨期比较优先覆盖不同公告。新版 I 遇到跨期比较时最多补两段全库候选，遇到锚定单一披露日的持股或负债率追问时，优先从该公司此前的披露补两段。日期或月份匹配为空时，检索范围回到该公司的全部公告。将在线运行打印的检索与作答文件路径传给 `s16_bench.py work report` 即可生成该次运行的报告。

默认按规则提取被担保方。第一条命令使用已归档的 184 份 Mistral 提取结果回放检索。第二条显式选择逐题模型对照，运行前配置 `MISTRAL_BASE_URL` 和对应的 `MISTRAL_API_KEY` 并启用主体提取。每次请求只含一道题的题面，提取结果按模型、提示词和题面缓存。需要新预测时，配置不全或服务不可用会报错。工作台的自由查询另按候选范围和题面决定是否调用。[工作台配置](../../docs/run_guide.md#启动交互工作台)

```bash
python -X utf8 scripts/s15_arch_compare.py work ../.. --bm25 --party-predictions work/borrowers_mistral-small-2603.json
python -X utf8 scripts/s15_arch_compare.py work ../.. --bm25 --party-model mistral-small-2603 --subject-output work/runs/new_subjects.json
python -X utf8 scripts/s16_bench.py work subjects runs/new_subjects.json
```

## 第 1 至 8 轮实验步骤

下列步骤记录历史数据生产过程。在独立工作目录中重做抽取及出题。新版 `s12` 会逐币种核对金额，结果可能改变事件的顺序。v1 题源中的 `eNNN` 引用原始顺序，`s16 build` 会校验三份冻结事件快照。

在本目录下执行；调用模型的步骤需要仓库根目录的 `.env`：DeepSeek 密钥和接口地址（`DEEPSEEK_*`）、Qwen 的 OpenAI 兼容接口（`LLM_BASE_URL`、`LLM_API_KEY`），以及 SiliconFlow 密钥（嵌入和重排）。第 6 轮起改用 Claude Haiku 5.5 和 GPT-6.2-sol，需要 `CLAUDE_*`、`GPT_*`，思考强度由 `CLAUDE_READER_EFFORT` 设定（见 `.env.example`）。

```bash
python -X utf8 scripts/s1_pick_companies.py work/candidates.json        # 选公司（可跳过）
python -X utf8 scripts/s2_download.py raw_pdf work/doc_meta.json         # 下载 PDF，约 57 MB
python -I -X utf8 scripts/s3_extract_text.py raw_pdf work/doc_meta.json work/docs_text.json
python -I -X utf8 scripts/s4_key_sentences.py work/docs_text.json work/key_sentences.md   # 供人工浏览
python -I -X utf8 scripts/s5_chunk.py work/docs_text.json work/chunks.json
python -I -X utf8 scripts/s6_resolve_gold.py work/questions_draft.json work/chunks.json work/questions.json
python -I -X utf8 scripts/s7_bm25_recall.py work/questions.json work/chunks.json ../..   # 仅检索，无需密钥
python -X utf8 scripts/s8_run_rag.py work ../.. deepseek-v4-flash                        # 闭卷 / 基线 / 给齐证据
python -X utf8 scripts/s9_role_eval.py work ../.. deepseek-v4-flash 3                     # 按角色逐项评分，每组 3 次

# 扩充题目
python -X utf8 scripts/s10_extract_facts.py work ../.. deepseek-v4-flash                  # 逐份公告全文抽取担保事项
python -X utf8 scripts/s10_extract_facts.py work ../.. qwen3.8-flash                      # 换一家厂商的模型独立再抽一遍
python -I -X utf8 scripts/s11_alias_and_check.py work deepseek-v4-flash                  # 简称表 + 名称对齐 + 漏项检查
python -I -X utf8 scripts/s11_alias_and_check.py work qwen3.8-flash
python -I -X utf8 scripts/s12_crosscheck.py work deepseek-v4-flash qwen3.8-flash         # 两次抽取逐份比对，只保留一致的公告
python -I -X utf8 scripts/s13_generate_questions.py work                                 # 套模板出题，生成 questions_v2.json
python -I -X utf8 scripts/s14_audit_questions.py work qwen3.8-flash                      # 原文落地 + 汇总完整性核查
QFILE=questions_v2.json TAG=_v2 python -X utf8 scripts/s8_run_rag.py work ../.. deepseek-v4-flash
QFILE=questions_v2.json TAG=_v2 python -X utf8 scripts/s9_role_eval.py work ../.. deepseek-v4-flash 3

# 检索架构对比（第 6 轮）：先只算检索，再加 --answer N 让模型作答 N 次
python -X utf8 scripts/s15_arch_compare.py work ../.. claude-haiku-5-5
SEM=8 python -X utf8 scripts/s15_arch_compare.py work ../.. claude-haiku-5-5 --answer 3 --variants A_base,B_k10,D_scope,I_party_dual

# 扩充主体（第 7 轮）：追加第二批公司，第一批的文件和题目不动
python -X utf8 scripts/s2_download.py raw_pdf work/doc_meta.json work/companies_batch2.json   # 追加到 doc_meta.json
python -I -X utf8 scripts/s3_extract_text.py raw_pdf work/doc_meta.json work/docs_text.json
python -I -X utf8 scripts/s5_chunk.py work/docs_text.json work/chunks.json
# 抽取有断点续跑缓存（work/s10_cache_<model>.jsonl）；超过 MAX_CHARS 字的公告按句切段；
# GPT 渠道约 2 分钟会断开非流式请求，长表格公告需 LLM_STREAM=1
LLM_TIMEOUT=300 python -X utf8 scripts/s10_extract_facts.py work ../.. claude-haiku-5-5
LLM_STREAM=1 LLM_TIMEOUT=300 MAX_CHARS=12000 python -X utf8 scripts/s10_extract_facts.py work ../.. gpt-6.2-sol
python -I -X utf8 scripts/s11_alias_and_check.py work claude-haiku-5-5
python -I -X utf8 scripts/s11_alias_and_check.py work gpt-6.2-sol
python -I -X utf8 scripts/s12_crosscheck.py work claude-haiku-5-5 gpt-6.2-sol events_verified_b2.json
GEN_TAG=_b2 QPREFIX=B ONLY_CODES=work/companies_batch2.json python -I -X utf8 scripts/s13_generate_questions.py work
GEN_TAG=_b2 python -I -X utf8 scripts/s14_audit_questions.py work
# questions_b2.json 生成后有两处人工复核修改（B016 剔除、B022 改题干），重新生成会丢失，见 RESULTS.md 第 7 轮

# 第 8 轮：补跨期汇总题 + 第三批同行业公司
# 补题：放宽窗口完整性规则（AGG_RULE=party），只出跨期题，写入 questions_agg.json
GEN_TAG=_b2 QPREFIX=X ONLY_TYPES=跨期汇总,跨期求和 AGG_RULE=party CAP=8 N_OVERRIDE=跨期汇总=40,跨期求和=20   QOUT=questions_agg.json python -I -X utf8 scripts/s13_generate_questions.py work
# 审核必须用覆盖被审公告的抽取结果，否则“疑似漏项”检查看不到
AUDIT_MODELS=claude-haiku-5-5,gpt-6.2-sol QOUT=questions_agg.json GEN_TAG=_b2 python -X utf8 scripts/s14_audit_questions.py work
# 第三批：下载、转文本、切块同上（companies_batch3.json）；s10 有缓存，只抽新增公告
python -I -X utf8 scripts/s12_crosscheck.py work claude-haiku-5-5 gpt-6.2-sol events_verified_b3.json
GEN_TAG=_b3 QPREFIX=C ONLY_CODES=work/companies_batch3.json AGG_RULE=party CAP=12 N_OVERRIDE=跨期汇总=20   python -I -X utf8 scripts/s13_generate_questions.py work
AUDIT_MODELS=claude-haiku-5-5,gpt-6.2-sol GEN_TAG=_b3 python -X utf8 scripts/s14_audit_questions.py work
# 30 家公司库上评测全部题目；作答逐次写入 work/s15_cache_<model>.jsonl，中断后重跑只补缺的
QSETS=questions.json,questions_v2.json,questions_v3.json,questions_b2.json,questions_agg.json,questions_b3.json SEM=8   python -X utf8 scripts/s15_arch_compare.py work ../.. claude-haiku-5-5 --answer 3 --variants A_base,B_k10,D_scope,H_party_cov,I_party_dual
```

`raw_pdf/`、`docs_text.json`、`chunks.json`（及其 `_batch1` 备份）、`key_sentences.md`、抽取缓存和向量缓存不进 git，按上面的步骤重建。

## 文件

| 路径 | 内容 |
|---|---|
| `work/questions_draft.json` | 手写题目：问题、标准答案、评分要点、证据定位短语 |
| `work/questions.json` | 解析后的题目，附每一跳的标准证据段 ID |
| `work/chunks.json` | 检索库；`text_with_header` 为带公告头的版本 |
| `work/key_sentences.md` | 每份公告的候选担保句，供人工浏览 |
| `work/doc_meta.json` | 434 份公告（三批）的代码、日期、标题和巨潮链接 |
| `work/run_deepseek-v4-flash.json` | 三组条件的逐题回答、检索结果和评分 |
| `work/role_eval_deepseek-v4-flash.json` | 结构化输出的逐次回答与角色评分 |
| `work/facts_<model>.json` | 各模型的全文抽取结果（按公告逐条，附原文引用）；定稿使用 flash 与 Qwen 两份，pro 为早期对照 |
| `work/alias_table.json` | 从“以下简称”定义建立的简称表，分公告级和公司级 |
| `work/events_verified.json` | 两次抽取一致的公告及其中的新签/展期事件 |
| `work/questions_v2.json` | 扩充后的 56 道题，每跳附等价证据段 |
| `work/audit_v2.md` | 每道题的原文依据与完整性核查记录 |
| `work/questions_v3.json` | 手工出的 11 道多方结构题（第 5 轮） |
| `work/arch_retrieval_batch1.json` | 8 家公司库上各检索方案取回的段落 |
| `work/arch_answers_claude-haiku-5-5_batch1.json` | 8 家公司库上 Haiku 5.5 的逐次作答与评分（effort medium） |
| `work/facts_claude-haiku-5-5.json`、`work/facts_gpt-6.2-sol.json` | 第 7 轮两模型对 293 份公告的全文抽取 |
| `work/events_verified_b2.json` | 第 7 轮两模型一致的公告与事件（20 家） |
| `work/questions_b2.json`、`work/audit_b2.md` | 第二批公司的 31 道题（30 道可用）及审核记录 |
| `work/questions_agg.json`、`work/audit_agg.md` | 放宽规则后补出的 34 道跨期汇总题（27 道可用）及审核记录 |
| `work/events_verified_b3.json` | 第 8 轮两模型一致的公告与事件（30 家；前 20 家与 `_b2` 相同） |
| `work/questions_b3.json`、`work/audit_b3.md` | 第三批公司的 44 道题及审核记录 |
| `work/arch_retrieval_20co.json` / `arch_retrieval.json` | 20 家公司库 / 30 家公司库的检索结果 |
| `work/arch_answers_claude-haiku-5-5_20co.json` / `arch_answers_claude-haiku-5-5.json` | 20 家公司库（第 7、8 轮）/ 30 家公司库（第 8 轮，184 题 × 5 方案 × 3 次）的作答 |
| `work/guarantee_bench_v1.json` | 合并后的评测集（184 题），各题注明来源、公司批次、题型大类 |
| `work/bench_report.md` | 评测集指标的离线报告（`s16_bench.py report` 生成） |
| `H_architecture.html` | 历史作答重评、新版选段规则、M11 原文对照和第 8 轮架构存档 |
| `RESULTS.md` | 试点结论（第 1–8 轮） |
