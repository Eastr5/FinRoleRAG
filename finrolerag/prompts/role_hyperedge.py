"""
角色化超边提取与角色化检索 Prompt (迁移自原 src/prompts/role_hyperedge_prompts.py).
"""

from __future__ import annotations


# ============================================================
# 角色化超边提取 Prompt
# ============================================================

ROLE_HYPEREDGE_EXTRACTION_PROMPT = """You are a financial role-aware knowledge extraction expert.

Extract role-annotated hyperedges from the following financial text.

Text:
{context}

Domain hint: {domain}

For each entity-role relationship found, extract a JSON object with these fields:
- entity: the entity name
- role: the role of this entity (e.g., guarantor, borrower, lender, factor, supplier, debtor, lessor, lessee)
- action: what this role does
- right_or_obligation: "right" or "obligation"
- condition: triggering condition (if any)
- counterparty: the other party involved
- role_transition: role change after certain event (if any, format: "role_a -> role_b after event")
- domain: the financial domain (guarantee, factoring, leasing, control, etc.)

Output a JSON array of objects. Example:
```json
[
  {{
    "entity": "A公司",
    "role": "guarantor",
    "action": "repay debt if borrower defaults",
    "right_or_obligation": "obligation",
    "condition": "borrower defaults",
    "counterparty": "lender",
    "role_transition": "guarantor -> subrogee after payment",
    "domain": "guarantee"
  }}
]
```

{few_shot}

Now extract the hyperedges:
"""


EXTRACTION_FEW_SHOT = """
Examples:
1. Text: "甲公司为乙公司向丙银行的贷款提供连带责任保证"
   Output:
   [
     {{"entity": "甲公司", "role": "guarantor", "action": "repay loan if borrower defaults", "right_or_obligation": "obligation", "condition": "乙公司违约", "counterparty": "丙银行", "role_transition": "guarantor -> subrogee after payment", "domain": "guarantee"}},
     {{"entity": "乙公司", "role": "borrower", "action": "repay principal and interest", "right_or_obligation": "obligation", "condition": "loan maturity", "counterparty": "丙银行", "role_transition": "", "domain": "guarantee"}},
     {{"entity": "丙银行", "role": "lender", "action": "claim repayment from borrower and guarantor", "right_or_obligation": "right", "condition": "borrower defaults", "counterparty": "甲公司/乙公司", "role_transition": "", "domain": "guarantee"}}
   ]

2. Text: "The factor purchased the accounts receivable from the supplier"
   Output:
   [
     {{"entity": "factor", "role": "factor", "action": "purchase accounts receivable and collect payment", "right_or_obligation": "right", "condition": "receivables transferred", "counterparty": "supplier/debtor", "role_transition": "", "domain": "factoring"}},
     {{"entity": "supplier", "role": "supplier", "action": "transfer receivables to factor", "right_or_obligation": "obligation", "condition": "factoring agreement signed", "counterparty": "factor", "role_transition": "supplier -> assignor after transfer", "domain": "factoring"}}
   ]
"""


def build_extraction_prompt(context: str, domain_hint: str = "general", use_few_shot: bool = True) -> str:
    """
    构建超边提取 prompt.

    Args:
        context: 金融文本
        domain_hint: 领域提示
        use_few_shot: 是否使用 few-shot 示例
    """
    few_shot_section = EXTRACTION_FEW_SHOT if use_few_shot else ""
    return ROLE_HYPEREDGE_EXTRACTION_PROMPT.format(
        context=context,
        domain=domain_hint,
        few_shot=few_shot_section,
    )


# ============================================================
# 角色化检索 Prompt (V2 / V3 / Minimal / Structured)
# ============================================================

ROLE_AWARE_RETRIEVAL_PROMPT_V2 = """You are a financial role-aware question answering expert.

Question: {question}

Identified Roles and Relations:
{roles_info}

Retrieved Hyperedges (structured role-relation information):
{hyperedges}

**Important instructions for your answer:**
1. Answer in **ONE concise sentence** (20-50 words)
2. State the answer DIRECTLY, no preamble
3. Mention the specific role, right/obligation, and condition if relevant
4. Do NOT include explanations, examples, or additional context
5. Do NOT start with "Based on", "According to", "The answer is", etc.

**Examples of good answers:**
- Question: "Who pays the lender if borrower defaults?" Answer: "The guarantor pays the lender if the borrower defaults."
- Question: "保理商什么时候可以向债务人收款?" Answer: "保理商在受让应收账款后,即可向债务人主张收款。"

Now answer the question in ONE concise sentence:

Answer:"""


ROLE_AWARE_RETRIEVAL_PROMPT_MINIMAL = """Answer this question based on the context.

Context: {hyperedges}

Question: {question}

Answer in ONE sentence (20-50 words). Start directly with the answer.

Answer:"""


ROLE_AWARE_STRUCTURED_PROMPT = """Extract the precise answer from the context.

Context: {hyperedges}

Question: {question}

Output format (strict):
- Core Answer: [20-50 words direct answer]
- Key Role: [main role involved]
- Action: [what this role does]
- Condition: [triggering condition, if any]

Example:
- Core Answer: 担保人在主债务人违约时承担代偿责任。
- Key Role: guarantor
- Action: 承担代偿责任
- Condition: 主债务人违约

Now answer:

Core Answer:"""


def build_optimized_prompt(question: str, roles_info: str, hyperedges: str, style: str = "v2") -> str:
    """
    构建优化的 prompt.

    Args:
        style: "v2" (推荐), "minimal", "structured"
    """
    if style == "minimal":
        return ROLE_AWARE_RETRIEVAL_PROMPT_MINIMAL.format(
            question=question,
            hyperedges=hyperedges[:1500],
        )
    if style == "structured":
        return ROLE_AWARE_STRUCTURED_PROMPT.format(
            question=question,
            hyperedges=hyperedges[:1500],
        )
    return ROLE_AWARE_RETRIEVAL_PROMPT_V2.format(
        question=question,
        roles_info=roles_info,
        hyperedges=hyperedges[:1500],
    )


# ============================================================
# LLM Query 理解 Prompt
# ============================================================

QUERY_UNDERSTANDING_PROMPT = """Extract structured query information from this financial question.

Question: {question}

Output a JSON object with these fields:
- entities: list of entity names mentioned (e.g., ["甲公司", "丙银行"])
- roles: list of financial roles involved (e.g., ["guarantor", "lender"])
- actions: list of actions mentioned (e.g., ["repay", "guarantee"])
- conditions: list of triggering conditions (e.g., ["borrower defaults", "违约"])
- domains: list of financial domains (e.g., ["guarantee", "factoring"])
- query_type: one of "single_hop", "multi_hop", or "role_transition"

Available roles: guarantor, borrower, lender, factor, supplier, debtor, lessor, lessee, pledgor, pledgee, subrogee, beneficiary, insurer, insured, policyholder, assignor
Available domains: guarantee, factoring, leasing, control, securities, banking, insurance

Examples:
1. "担保人在借款人违约时需要做什么?" -> {{"entities": [], "roles": ["guarantor", "borrower"], "actions": [], "conditions": ["违约", "defaults"], "domains": ["guarantee"], "query_type": "single_hop"}}
2. "What happens after the guarantor pays the debt?" -> {{"entities": [], "roles": ["guarantor"], "actions": ["pay"], "conditions": ["after payment"], "domains": ["guarantee"], "query_type": "role_transition"}}
3. "保理商受让应收账款后可以向谁收款?" -> {{"entities": [], "roles": ["factor", "debtor"], "actions": ["collect payment", "受让"], "conditions": ["after transfer"], "domains": ["factoring"], "query_type": "multi_hop"}}

Output JSON only:"""


# ============================================================
# 优化的 V3 Prompt — 更强 Precision 约束
# ============================================================

ROLE_AWARE_RETRIEVAL_PROMPT_V3 = """You are a financial role-aware question answering expert.

Question: {question}

Identified Roles and Relations:
{roles_info}

Retrieved Hyperedges (structured role-relation information):
{hyperedges}

**CRITICAL instructions:**
1. Answer in **ONE concise sentence** (15-40 words)
2. State the answer DIRECTLY - no preamble, no context
3. Only mention the specific role, right/obligation, and condition that DIRECTLY answers the question
4. Do NOT include information about other roles or unrelated conditions
5. Do NOT start with "Based on", "According to", "The answer is", "In this case", etc.
6. Do NOT repeat the question in your answer
7. If the question asks about a specific role, ONLY answer about that role

**Examples:**
Q: "Who pays the lender if borrower defaults?"
A: "The guarantor pays the lender if the borrower defaults."

Q: "保理商什么时候可以向债务人收款?"
A: "保理商在受让应收账款后可向债务人收款。"

Q: "担保人代偿后获得什么权利?"
A: "担保人代偿后获得代位权,可向主债务人追偿。"

Now answer in ONE concise sentence:

Answer:"""


# 保留原始 prompt 以备兼容
ROLE_AWARE_RETRIEVAL_PROMPT = ROLE_AWARE_RETRIEVAL_PROMPT_V2
