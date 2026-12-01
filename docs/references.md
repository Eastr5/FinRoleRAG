# 相关文献索引

本仓库不直接附带外部论文 PDF，以下列出项目设计、评测协议修正与诊断分析直接参考的核心文献及 arXiv 链接，便于追溯与复核。

## 1. 超图与图检索增强生成（GraphRAG / HyperGraphRAG）

- **HyperGraphRAG**: Haoran Luo et al., *HyperGraphRAG: Retrieval-Augmented Generation via Hypergraph-Structured Knowledge Representation*, 2025. [arXiv:2503.21322](https://arxiv.org/abs/2503.21322)
- **HyperGraphPro**: Park et al., *HyperGraphPro: Structure-Aware Hypergraph Retrieval*, 2026. [arXiv:2601.17755](https://arxiv.org/abs/2601.17755)（本项目 `ours_structure_aware` 检索重排思路的参考来源）
- **GraphRAG-Bench**: Xiang et al., *When to use Graphs in RAG: A Comprehensive Analysis for Graph Retrieval-Augmented Generation*, 2025. [arXiv:2506.05690](https://arxiv.org/abs/2506.05690)
- **Unbiased GraphRAG Evaluation**: Zeng et al., *Towards Unbiased Evaluation of GraphRAG*, 2025. [arXiv:2506.06331](https://arxiv.org/abs/2506.06331)
- **知识超图理论（中文综述）**：田玲等，《知识超图研究综述》，《计算机应用》2021, 41(8): 2161–2186（明确以金融担保链作为典型多元超关系案例）

## 2. 检索价值边界与 Reader 能力交互

- **RAG 原始论文**: Patrick Lewis et al., *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks*, NeurIPS 2020. [arXiv:2005.11401](https://arxiv.org/abs/2005.11401)
- **Diminishing Returns of RAG**: Ding et al., 2025. [arXiv:2502.11400](https://arxiv.org/abs/2502.11400)（强模型时代复杂检索增强边际增益缩水）
- **Sufficient Context**: Joren et al., *Sufficient Context: A New Lens on Retrieval Augmented Generation Systems*, 2025. [arXiv:2411.06037](https://arxiv.org/abs/2411.06037)
- **Parametric vs. Non-Parametric Knowledge**: Farahani & Johansson, 2024. [arXiv:2410.05162](https://arxiv.org/abs/2410.05162)

## 3. 关系方向性与评测方法论

- **Reversal Curse**: Lukas Berglund et al., *The Reversal Curse: LLMs trained on "A is B" fail to learn "B is A"*, ICLR 2024. [arXiv:2309.12288](https://arxiv.org/abs/2309.12288)
- **Relation Direction Recognition**: Lyu et al., 2021. [arXiv:2105.09045](https://arxiv.org/abs/2105.09045)（整体 F1 掩盖关系方向能力差异）
- **Judging Bias in Reasoning Models**: 2025. [arXiv:2504.09946](https://arxiv.org/abs/2504.09946)

## 4. 金融与法律问答基准

- **CUAD**: Dan Hendrycks et al., *CUAD: An Expert-Annotated NLP Dataset for Legal Contract Review*, NeurIPS 2021. [arXiv:2103.06268](https://arxiv.org/abs/2103.06268)
- **OmniEval**: Wang et al., *OmniEval: An Omnidirectional and Automatic RAG Evaluation Benchmark in Financial Domain*, 2024. [arXiv:2412.13018](https://arxiv.org/abs/2412.13018)
- **SMARTFinRAG**: Zha, 2025. [arXiv:2504.18024](https://arxiv.org/abs/2504.18024)
- **GraphRAG-FI**: Guo et al., 2025. [arXiv:2503.13804](https://arxiv.org/abs/2503.13804)
- **FinReflectKG-MultiHop**: 2025. [arXiv:2510.02906](https://arxiv.org/abs/2510.02906)
- **HalluGraph**: Noël et al., 2025. [arXiv:2512.01659](https://arxiv.org/abs/2512.01659)
