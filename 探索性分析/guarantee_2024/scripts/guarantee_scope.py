"""Query-visible company, counterparty and disclosure-window hints for the guarantee pilot."""
import collections
import re

from guarantee_names import normalized, usable_alias

PARTY_END = r"(?:提供|新签|在|向|与|的(?:借款|贷款|饲料原料采购|采购|融资|授信))"
PARTY = re.compile(r"[为给]([^，；。？、\n]{2,80}?)" + PARTY_END)
CROSS_FILING = re.compile(
    r"(?:两|多|各|几)份.{0,15}公告|从.{0,30}公告到|先后|哪几笔|"
    r"(?:全年|年内|20\d{2}年(?!\s*\d{1,2}月)).{0,40}(?:一共|总共|共计|累计|合计|分别(?:是)?为(?:谁|哪些|哪家)|分别涉及)|"
    r"(?:代偿|追偿).{0,50}(?:原本|原先|此前|最初).{0,12}(?:角色|身份|关系)|"
    r"(?:代偿|追偿).{0,40}(?:角色|身份).{0,8}(?:变化|改变|转换)|"
    r"不含额度预计.{0,12}(?:分别|合计)|新签或展期.{0,10}分别|"
    r"月(?:至|到)\d{1,2}月.{0,40}(?:分别|合计|累计)"
)
BACKGROUND_FIELD = re.compile(r"资产负债率|持股(?!份)|持有.{0,15}股权|股权(?:比例|结构)")
DAY = re.compile(r"(?:(20\d\d)年)?(\d{1,2})月(\d{1,2})日")
DISCLOSURE = re.compile(r"(?:披露|的(?:子公司|担保|进展|公告)|那笔|公告|担保进展)")
GENERIC_NAMES = {"公司", "本公司", "上市公司", "子公司", "全资子公司", "控股子公司", "本集团", "发行人",
                 "客户", "智利客户", "美国客户", "供应商", "甲方", "乙方", "银行"}


def party_of(question, names=()):
    """Prefer a filing-defined name at the borrower position, including names containing 与/向/在."""
    text = question.replace("（上市公司本身）", "")
    for start in re.finditer("[为给]", text):
        tail = normalized(text[start.end():])
        for name in names:  # normalized, longest first
            if tail.startswith(name) and re.match(PARTY_END, tail[len(name):]):
                return name
    match = PARTY.search(text)
    if not match or "和为" in match[1]:
        return None
    return match[1].strip()


def company_aliases(table):
    by_name = collections.defaultdict(set)
    sources = list(table.get("by_company", {}).items())
    sources.extend((did.split("_")[0], names) for did, names in table.get("by_filing", {}).items())
    for code, names in sources:
        for short, full in names.items():
            for value in (short, full):
                name = normalized(value)
                if len(name) >= 2 and name not in GENERIC_NAMES and usable_alias(name):
                    by_name[name].add(code)
    return dict(sorted(by_name.items(), key=lambda item: -len(item[0])))


def parse_scope(q, chunks, companies, aliases=None):
    text = re.sub(r"\b(20\d\d)[./-](\d{1,2})[./-](\d{1,2})(?!\d)",
                  r"\1年\2月\3日", q["question"], flags=re.ASCII)
    code = next((companies[n] for n in sorted(companies, key=len, reverse=True) if n in text), None)
    if not code and aliases:
        party = normalized(party_of(text, aliases) or "")
        owners = aliases.get(party, set())
        if len(owners) == 1:
            code = next(iter(owners))
    if not code:
        return None, None
    dates = {c["date"] for c in chunks if c["code"] == code}
    days = list(DAY.finditer(text))
    if days:
        # In “4月12日和11月7日披露” the verb applies to both days; a separately stated transaction date is not a filter.
        disclosed, joined = set(), set()
        prev_end, year = 0, None
        for day in days:
            if text[prev_end:day.start()].strip() not in ("和", "及", "与", "、"):
                joined.clear()
            year = day[1] or year
            if year:
                joined.add(f"{year}-{int(day[2]):02}-{int(day[3]):02}")
                if DISCLOSURE.match(text, day.end()):
                    disclosed.update(joined)
            prev_end = day.end()
        return code, (dates & disclosed) or None
    window = re.search(r"(20\d\d)年(\d{1,2})月(?:[至到](\d{1,2})月)?", text)
    if window:
        year, first, last = window.groups()
        matched = {d for d in dates if d[:4] == year and int(first) <= int(d[5:7]) <= int(last or first)}
        return code, matched or None
    return code, None


def select_evidence(ranked, chunks, cap, across_filings):
    ordered = [i for i, _ in ranked]
    if not across_filings:
        return ordered[:cap]
    seen, first = set(), []
    for i in ordered:
        doc = chunks[i]["doc_id"]
        if doc not in seen:
            first.append(i)
            seen.add(doc)
    return list(dict.fromkeys(first + ordered))[:cap]


def background_query(question, issuer, anchor_docs, filing_aliases):
    """Expand names using only the cited day's filings. Older reports may use the legal name."""
    expansions = collections.defaultdict(set)
    for doc in anchor_docs:
        for short, full in filing_aliases.get(doc, {}).items():
            if short in question and short != issuer and short not in GENERIC_NAMES and usable_alias(short):
                expansions[short].add(full)
    names = set()
    for values in expansions.values():
        if len(values) == 1:
            names.update(values)
    return " ".join([question, *sorted(name for name in names if name not in question)])


def check_issuer_omission(questions, filings, alias_table):
    """Remove only the leading issuer. Gold company labels are used to construct and score the probe."""
    companies = {d["company"]: d["code"] for d in filings}
    aliases = company_aliases(alias_table)
    counts = {k: collections.Counter() for k in ("公司名", "公司名及公告别名")}
    for q in questions:
        if not q.get("source_events") or len(q["companies"]) != 1:
            continue
        issuer = q["companies"][0]
        if not q["question"].startswith(issuer):
            continue
        masked = {"question": q["question"][len(issuer):]}
        for label, table in (("公司名", {}), ("公司名及公告别名", aliases)):
            code, _ = parse_scope(masked, filings, companies, table)
            outcome = "正确" if code == companies[issuer] else "未锁定" if code is None else "错误"
            counts[label][outcome] += 1
    return counts


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    from guarantee_questions import read_json

    parser = argparse.ArgumentParser(description="省略题首上市公司后的路由验证")
    parser.add_argument("work", type=Path)
    work = parser.parse_args().work
    for label, counts in check_issuer_omission(read_json(work / "guarantee_bench_v1.json"),
                                               read_json(work / "doc_meta.json"),
                                               read_json(work / "alias_table.json")).items():
        print(f"{label}（{sum(counts.values())} 题） 正确 {counts['正确']}，错误 {counts['错误']}，未锁定 {counts['未锁定']}")
