"""Question-only guaranteed-party extraction shared by the workbench and the guarantee pilot."""

import re
import unicodedata
from collections import defaultdict


def normalized(name):
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", str(name))).casefold()


def usable_alias(name):
    stripped = re.sub(r"[\s.,]", "", normalized(name))
    return stripped not in {"", "*", "co", "ltd", "limited", "coltd", "colimited", "llc", "inc", "spa",
                            "有限公司", "股份有限公司", "有限责任公司"}


PARTY_END = r"(?:提供|新签|在|向|与|的(?:借款|贷款|饲料原料采购|采购|融资|授信))"
PARTY_START = re.compile(r"(?<![因作认身成称])(?:为(?!什么|何|谁)|给)")
PARTY_STOP = r"(?:" + PARTY_END + r"|(?:以及|和|及|、)[为给])"
PARTY = re.compile(r"([^，；。？、\n]{2,80}?)" + PARTY_STOP)
NAMED_BORROWER = re.compile(r"被担保[人方](?:是|为|[：:])?([\w·（）().-]{2,60})(?=[，,。；？]|$)"
                            r"|对([^，,。；？、\n]{2,60}?)的担保(?:余额|金额|额度)")
NON_NAME = re.compile(r"谁|哪|什么|是否|分别|多少|提供|承担|涉及|持有|如何|怎样|的|[吗呢？]")
JOINT_BORROWERS = re.compile(r"([^，,；。？\n]{2,100}?)(?:分别|共同)?(?:提供|新签)")


GENERIC_NAMES = {"公司", "本公司", "该公司", "上市公司", "子公司", "全资子公司", "控股子公司", "本集团", "发行人",
                 "被担保方", "被担保人", "担保方", "债权人", "双方", "哪家公司",
                 "客户", "智利客户", "美国客户", "供应商", "甲方", "乙方", "银行", "其", "它", "该方"}
UNNAMED = re.compile(r"(?:这|那|该|本|上述|前述|相关)(?:一|两)?(?:笔|项|份)?(?:债务|贷款|借款|担保|业务|授信|公司|企业|子公司|项目|主体|融资|交易)")
OBLIGATION = re.compile(r"借款|借[的了入]|贷款|授信|履约|采购|融资|租赁|借钱|借贷")
ASKS_BORROWER = re.compile(r"(?:被担保[人方]|担保对象).{0,5}(?:是谁|是谁家|哪家|哪些|分别是)|为(?:谁|哪家|哪些).{0,6}(?:提供|担保)|各是(?:什么|哪种)角色")


def is_named_party(name):
    return len(name) >= 2 and name not in GENERIC_NAMES and not UNNAMED.fullmatch(name)


def needs_subject_model(question):
    return bool(OBLIGATION.search(question) and not ASKS_BORROWER.search(question))


def rule_borrowers(question, names=()):
    """Read named roles and 为/给 clauses; leave a role that the question asks for open."""
    text = question.replace("（上市公司本身）", "")
    found = []
    for start in PARTY_START.finditer(text):
        raw = text[start.end():]
        tail = normalized(raw)
        joint = JOINT_BORROWERS.match(raw)
        if joint and normalized(joint[1]) not in names:
            parts = [part.strip() for part in re.split(r"以及|[和与及、]", joint[1])]
            if len(parts) > 1 and all(not p.startswith(("为", "给")) and
                                      (normalized(p) in names or re.fullmatch(r"[\w·（）()-]{2,40}公司", p)
                                       and not NON_NAME.search(p)) for p in parts):
                found.extend(parts)
                continue
        for name in names:  # normalized, longest first
            if tail.startswith(name) and re.match(PARTY_STOP, tail[len(name):]):
                break
        else:
            match = PARTY.match(raw)
            if not match:
                continue
            name = match[1].strip()
        found.append(name)
    for match in NAMED_BORROWER.finditer(text):
        name = (match[1] or match[2]).strip()
        if not NON_NAME.search(name):
            found.append(name)
    return list(dict.fromkeys(name for name in found if is_named_party(normalized(name))))


def company_aliases(table):
    by_name = defaultdict(set)
    sources = list(table.get("by_company", {}).items())
    sources.extend((did.split("_")[0], names) for did, names in table.get("by_filing", {}).items())
    for code, names in sources:
        for short, full in names.items():
            for value in (short, full):
                name = normalized(value)
                if len(name) >= 2 and name not in GENERIC_NAMES and usable_alias(name):
                    by_name[name].add(code)
    return dict(sorted(by_name.items(), key=lambda item: -len(item[0])))


PROMPT = """从用户问题中提取明确点名的被担保方，即其债务或履约义务获得担保的主体。
逐个原样摘录名称，保留括号和英文限定词。多个主体分别列出。某方申请的贷款、授信或采购义务由他人担保时，
列出该申请人，即使问题问的是谁提供担保。单凭代偿款从谁付给谁无法确定最初被担保方。
担保方、债权人、交易对手及反担保方仅在题面也明确其为被担保方时才可列入。
询问被担保方是谁、只给代词、角色不确定时返回空数组。
仅依据这一道问题，不补写全称，不回答问题。输出 JSON 对象，borrowers 为名称数组。
问题如下（JSON 字符串）
"""
FORMAT = {"type": "json_schema", "json_schema": {
    "name": "guaranteed_parties", "strict": True, "schema": {
        "type": "object", "properties": {"borrowers": {"type": "array", "items": {"type": "string"}}},
        "required": ["borrowers"], "additionalProperties": False,
    },
}}


def grounded_borrowers(question, value):
    if not isinstance(value, list) or any(not isinstance(name, str) for name in value):
        raise ValueError("Expected an array of borrower names")
    text = normalized(question)
    names = {}
    for name in value:
        literal = normalized(name)
        if literal not in text or not is_named_party(literal):
            return []  # a partial list could silently discard another party's filing
        names.setdefault(literal, name.strip())
    return list(names.values())
