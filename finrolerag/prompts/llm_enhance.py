"""LLM 增强 Prompt 模板 — 从源 extension_agent/llm_enhancer.py 提到 prompts/ 层.

按工程范式: prompts/ 集中所有 LLM prompt 字符串, agents/ 调 build_prompt 用模板.
"""
from __future__ import annotations


NATURAL_REWRITE_PROMPT = """你是一名金融领域评测数据编辑, 负责对一道模板化痕迹较重的题目进行自然化改写。

【原始 context】
{context}

【原始 question】
{question}

【原始 golden_answer】
{answer}

【改写要求】
1. 保持核心法律关系/角色方向不变, 不改变题目的考点
2. 消除"批量生成"痕迹: 让公司名、金额、时间表述更具体且不重复
3. 句式自然化, 避免"What right does X have when Y defaults"这种过于模板化的英文, 也不要"如果X, 那么Y"这种过度对称的中文
4. context 与 question 长度保持合理(150-500字)
5. 答案保持准确、简洁, 不要随意加入新考点
6. 仅返回改写后的三段文本, 不要任何额外说明
7. 必须使用与原文相同的语言 (上面是中文就用中文, 英文就用英文)

【输出格式】严格 JSON, 字段名固定:
{{
  "context": "改写后的 context",
  "question": "改写后的 question",
  "golden_answer": "改写后的 golden_answer"
}}
"""


DIVERSIFY_ENTITY_PROMPT = """你是一名金融领域评测数据编辑, 需要对一道题目进行"实体多样化"改写。

【原始题目】
Context: {context}
Question: {question}
Answer: {answer}

【实体多样化要求】
1. 保持题目考点的法律关系/角色方向/题型完全不变
2. 将"甲公司/乙公司"等占位符替换为更具体的公司名称 (如"深圳前海科创有限公司" / "海南海航集团" 等)
3. 金额、时间、合同编号等数字可以微调, 但要保持量级一致
4. 答案要相应调整人名为题目中一致的具体公司
5. 必须使用与原文相同的语言

【输出格式】严格 JSON:
{{
  "context": "改写后的 context",
  "question": "改写后的 question",
  "golden_answer": "改写后的 golden_answer"
}}
"""


REPHRASE_NATURAL_PROMPT = """你是一名金融领域评测数据编辑, 需要把一道"句式僵硬"的题目改写为自然语言。

【原始题目】
Context: {context}
Question: {question}
Answer: {answer}

【自然化要求】
1. 保留全部考点信息, 答案要准确
2. question 改为用户真实可能问的句式 (如"在...情况下, X可以怎么做?" / "What can X do if Y defaults?")
3. context 保持事实陈述, 避免明显的"模板槽位"痕迹
4. 不要扩展考点, 不要改变 right_obligation 性质
5. 必须使用与原文相同的语言

【输出格式】严格 JSON:
{{
  "context": "改写后的 context",
  "question": "改写后的 question",
  "golden_answer": "改写后的 golden_answer"
}}
"""


__all__ = [
    "NATURAL_REWRITE_PROMPT",
    "DIVERSIFY_ENTITY_PROMPT",
    "REPHRASE_NATURAL_PROMPT",
]
