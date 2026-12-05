# 工作台的合同原文

`source_documents.json.gz` 供用户打开来源时读取。检索索引仍使用 `chunks_v2.json`。原文包保存了 93 份 CUAD 合同和 41 份 ContractNLI 保密协议的发布版文本、片段指纹和原文字符范围。

- **CUAD v1** 由 The Atticus Project 发布，作者为 Dan Hendrycks 等。原文取自发布版 `CUAD_v1.json` 的合同标题和正文，依照 CC BY 4.0 许可使用。[数据集与许可](https://www.atticusprojectai.org/cuad/) · [本包采用的发布版本](https://huggingface.co/datasets/theatticusproject/cuad/blob/a3c393f5d103fd0c516374e4fdff676c8176dcb1/CUAD_v1/CUAD_v1.json)
- **ContractNLI** 由 Yuta Koreeda 和 Christopher D. Manning 发布于 2021 年。原文取自官方 `contract-nli.zip` 三个划分中的 `documents`，保留原始文件名和发布方记录的网址，依照 CC BY 4.0 许可使用。[项目、论文与下载](https://stanfordnlp.github.io/contract-nli/) · [CC BY 4.0 许可](https://creativecommons.org/licenses/by/4.0/)

本项目筛选与库内条款匹配的文件，保留正文的原有措辞和空白。匹配时忽略排版空白，将 CUAD 的 `<omitted>` 拆成多个原文范围。5 条 ContractNLI 条款在两份协议中出现，阅读器列出各自的两份候选文件。原文包仅收录正文、来源及片段索引。

在仓库根目录使用官方数据重建：

```bash
python scripts/build_workbench_sources.py --cuad-json /path/to/CUAD_v1.json --contract-nli-zip /path/to/contract-nli.zip
```
