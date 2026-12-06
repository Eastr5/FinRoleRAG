"""Filing metadata lookup and deterministic query variations for RealFinAnn."""

from __future__ import annotations

import datetime
import hashlib
import re
from collections import defaultdict
from collections.abc import Iterator

from finrolerag.query.hybrid_store import BilingualBM25

_DATE = re.compile(r"(?<!\d)(\d{4})\s*(?:年|[-/.])\s*(\d{1,2})\s*(?:月|[-/.])\s*(\d{1,2})(?:\s*日)?(?!\d)")
_CODE = re.compile(
    r"(?<![A-Za-z0-9])(?P<prefix>SH|SZ|BJ)?(?P<digits>\d{6})(?:\.(?P<suffix>SH|SZ|BJ))?(?![A-Za-z0-9])",
    re.I,
)
_ORG = re.compile(
    r"([\u4e00-\u9fa5]{2,26}(?:集团股份有限公司|股份有限公司|有限责任公司|集团有限公司|有限公司|合伙企业|证券|银行|信托|人民法院|法院))"
)
# Match a release within one clause. 股票质押式回购 is a pledge transaction.
_FILING_EVENT = re.compile(
    r"(?P<release>解除(?:(?!冻结|回购|增持|减持)[^及暨和与并、，。；！？,;!?\r\n]){0,8}?质押"
    r"|质押(?:登记)?(?:的|已经?|被)?解除|解押|解质押?)"
    r"|质押|(?<!质押式)回购|冻结|增持|减持"
)
VARIANTS = ("original", "paraphrase", "company_full", "stock_code", "slash_date", "no_date")


def _filing_event_names(text: str) -> Iterator[str]:
    for match in _FILING_EVENT.finditer(text):
        yield "解除质押" if match.lastgroup == "release" else match.group()


def filing_events(text: str) -> set[str]:
    return set(_filing_event_names(text))


def filing_event(text: str, *, include_role: bool = True) -> str:
    """Use the first event named in the question, ahead of later role mentions."""
    return next(_filing_event_names(text), "质押" if include_role and "质权" in text else "")


def query_date(text: str) -> str | None:
    dates = set()
    for m in _DATE.finditer(text):
        try:
            dates.add(datetime.date(*map(int, m.groups())).isoformat())
        except ValueError:
            continue
    return dates.pop() if len(dates) == 1 else None


def without_query_dates(text: str) -> str:
    """Remove full dates before applying a date-only clarification."""
    return _DATE.sub("", text)


class FilingCatalog:
    def __init__(self, chunks: list[dict]):
        self.chunks = chunks
        self.names = defaultdict(set)
        self.codes = defaultdict(set)
        self.indices = defaultdict(list)
        for i, c in enumerate(chunks):
            m = c["metadata"]
            stock = m["stock_code"]
            self.indices[stock].append(i)
            self.codes[re.sub(r"\D", "", stock)].add(stock)
            for name in (m["company_full"], m["company_short"]):
                if len(name) >= 2:
                    self.names[name].add(stock)

    def parse(self, question: str) -> dict:
        names = sorted((name for name in self.names if name in question), key=lambda n: (-len(n), n))
        stocks = {s for n in names for s in self.names[n]}
        for m in _CODE.finditer(question):
            exchanges = {x.upper() for x in (m["prefix"], m["suffix"]) if x}
            if not exchanges and re.match(r"\s*(?:股(?!票|权|东|价)|[元万亿%％])", question[m.end() :]):
                continue
            stocks.update(
                s for s in self.codes.get(m["digits"], ()) if not exchanges or exchanges == {s[:2].upper()}
            )
        orgs = [re.sub(r"^(?:在|由|向|对|将|与|和|股东|关于)+", "", o) for o in _ORG.findall(question)]
        return {
            "companies": names,
            "stock_codes": sorted(stocks),
            "orgs": list(dict.fromkeys(o for o in orgs if len(o) >= 4)),
            "date": query_date(question),
        }

    def scope(self, parsed: dict) -> list[int]:
        if parsed["stock_codes"]:
            return sorted(i for stock in parsed["stock_codes"] for i in self.indices[stock])
        orgs = parsed["orgs"]
        if not orgs:
            return []
        return [
            i
            for i, c in enumerate(self.chunks)
            if any(o in c["metadata"].get("doc_entities", []) or o in c["text"] for o in orgs)
        ]


class FilingBM25:
    """Exact issuer/date filter when available, then lexical ranking of raw passages."""

    def __init__(self, chunks: list[dict]):
        self.chunks = chunks
        self.catalog = FilingCatalog(chunks)
        self.bm25 = BilingualBM25()
        self.bm25.build([c["text"] for c in chunks])

    def search(self, question: str, k: int = 5) -> tuple[list[dict], int]:
        parsed = self.catalog.parse(question)
        pool = self.catalog.scope(parsed) or list(range(len(self.chunks)))
        if parsed["date"]:
            exact = [i for i in pool if self.chunks[i]["metadata"]["announce_date"] == parsed["date"]]
            pool = exact or pool
        ranked = sorted(
            self.bm25.score_candidates(question, pool),
            key=lambda pair: (-pair[0], self.chunks[pair[1]]["chunk_id"]),
        )
        return [self.chunks[i] for _, i in ranked[:k]], len({self.chunks[i]["doc_id"] for i in pool})


def vary_question(q: dict, variant: str) -> dict:
    if variant == "original":
        return dict(q)
    if variant not in VARIANTS:
        raise ValueError(f"Unknown query variant {variant}")
    fields = q["gold_fields"]
    # The renderer edits only the original question's issuer/date prefix. Its
    # inputs exclude target role, shares, amount and evidence text.
    name = fields["company_short"]
    iso = datetime.date.fromisoformat(fields["announce_date"])
    date_text = f"{iso.year}年{iso.month}月{iso.day}日"
    prefix = f"在{name}{date_text}披露的"
    text = q["question"]
    if not text.startswith(prefix):
        raise ValueError(f"Unrecognised original question prefix for {q['id']}")
    event, body = text[len(prefix) :].split("公告中，", 1)
    if variant == "paraphrase":
        text = f"{body}请以{name}于{date_text}发布的{event}公告为准。"
    elif variant == "company_full":
        text = text.replace(prefix, f"在{fields['company_full']}{date_text}披露的", 1)
    elif variant == "stock_code":
        digits = re.sub(r"\D", "", fields["stock_code"])
        text = text.replace(prefix, f"在股票代码{digits}于{date_text}披露的", 1)
    elif variant == "slash_date":
        text = text.replace(date_text, iso.strftime("%Y/%m/%d"), 1)
    else:
        text = text.replace(date_text, "", 1)
    return {**q, "id": f"{q['id']}__{variant}", "source_id": q["id"], "variant": variant, "question": text}


def issuer_holdout(stock: str) -> bool:
    return int.from_bytes(hashlib.sha256(stock.encode()).digest()[:4], "big") % 5 == 0
