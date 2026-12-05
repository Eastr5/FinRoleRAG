# 担保公告多主体多跳试点（2024）

验证三件事：真实担保公告能否作为检索语料；按业务场景出的题是否成立；现有检索链路在哪一跳出错。

## 数据

- 来源：巨潮资讯网 2024 年公告（经 AKShare `stock_zh_a_disclosure_report_cninfo` 检索“担保”）
- 公司：海康威视、英科医疗、密尔克卫、四川长虹、南钢股份、阳光电源、华统股份、博世科
- 规模：166 份公告（135 份担保进展公告），切成 1,322 段（约 450 字/段，按句切分，相邻段重叠一句）
- 试点题：17 道，人工逐条核对原文；每题记录每一跳证据所在的公告和段落

## 复现

在本目录下执行；调用模型的步骤需要仓库根目录的 `.env`：DeepSeek 密钥和接口地址（`DEEPSEEK_*`）、Qwen 的 OpenAI 兼容接口（`LLM_BASE_URL`、`LLM_API_KEY`），以及 SiliconFlow 密钥（嵌入和重排）。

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
```

`raw_pdf/`、`docs_text.json`、`chunks.json`、`key_sentences.md` 和向量缓存不进 git，按上面的步骤重建。

## 文件

| 路径 | 内容 |
|---|---|
| `work/questions_draft.json` | 手写题目：问题、标准答案、评分要点、证据定位短语 |
| `work/questions.json` | 解析后的题目，附每一跳的标准证据段 ID |
| `work/chunks.json` | 检索库；`text_with_header` 为带公告头的版本 |
| `work/key_sentences.md` | 每份公告的候选担保句，供人工浏览 |
| `work/doc_meta.json` | 166 份公告的代码、日期、标题和巨潮链接 |
| `work/run_deepseek-v4-flash.json` | 三组条件的逐题回答、检索结果和评分 |
| `work/role_eval_deepseek-v4-flash.json` | 结构化输出的逐次回答与角色评分 |
| `work/facts_<model>.json` | 各模型的全文抽取结果（按公告逐条，附原文引用）；定稿使用 flash 与 Qwen 两份，pro 为早期对照 |
| `work/alias_table.json` | 从“以下简称”定义建立的简称表，分公告级和公司级 |
| `work/events_verified.json` | 两次抽取一致的公告及其中的新签/展期事件 |
| `work/questions_v2.json` | 扩充后的 56 道题，每跳附等价证据段 |
| `work/audit_v2.md` | 每道题的原文依据与完整性核查记录 |
| `RESULTS.md` | 试点结论 |
