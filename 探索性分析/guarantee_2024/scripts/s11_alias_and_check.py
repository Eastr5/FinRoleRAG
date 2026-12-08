"""Step 11: build per-company alias table from "（以下简称“X”）" definitions, canonicalize fact entities,
then run omission checks: known-fact recall and self-reported counts."""
import sys, json, re, collections as C
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from guarantee_names import after_unmatched_close, usable_alias

WORK = sys.argv[1]
MODEL = sys.argv[2] if len(sys.argv) > 2 else "deepseek-v4-flash"
n = lambda s: re.sub(r"\s+", "", str(s)).replace("(", "（").replace(")", "）")
docs = json.load(open(f"{WORK}/docs_text.json", encoding="utf-8"))
facts = json.load(open(f"{WORK}/facts_{MODEL}.json", encoding="utf-8"))

# 1) alias table: full name immediately followed by （以下简称“short”）; also 释义 tables “short 指 full”
DEF = re.compile(r"([\u4e00-\u9fa5A-Za-z0-9（）().,&\- ]{4,60}?(?:有限公司|有限责任公司|股份有限公司|B\.V\.|Limited|LIMITED|LLC|SpA|PTE\.LTD\.|Co\.,Ltd\.))（以下简称[“\"]([^”\"]{2,20})[”\"]")
SHIYI = re.compile(r"([\u4e00-\u9fa5A-Za-z]{2,12})指([\u4e00-\u9fa5（）()]{6,40}?(?:有限公司|有限责任公司|股份有限公司))")
PREFIX = re.compile(r"^(?:.*?[，。；：、]|.*?）|公司|本公司|同意为|与|及|为|其|下属|全资|控股|子公司|孙公司|的)+")
def clean_full(full):
    """drop leading clause noise such as '公司下属子公司' / '）与全资孙公司' / '（以上财务数据经审计）（十一）'."""
    full = after_unmatched_close(full)
    full = re.sub(r"^.*?(?:情况概述|事项概述|基本情况|概述)", "", full)
    prev = None
    while prev != full:
        prev = full
        full = re.sub(r"^(?:[，。；：、）)与及为其的向]|本公司|公司|同意|下属|全资|控股|子公司|孙公司|经销商|上述被担保人)", "", full)
    return full
alias = C.defaultdict(dict)     # code -> short -> full (first definition seen)
alias_doc = C.defaultdict(dict) # doc_id -> short -> full (same short name may differ across filings)
for d in docs:
    t = n(d["text"])
    for full, short in DEF.findall(t):
        full = clean_full(full)
        if not usable_alias(full):
            continue
        alias[d["code"]].setdefault(short, full)
        alias_doc[d["doc_id"]].setdefault(short, full)
    for short, full in SHIYI.findall(t):
        alias[d["code"]].setdefault(short, clean_full(full))
json.dump({"by_company": alias, "by_filing": alias_doc}, open(f"{WORK}/alias_table.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
conflicts = [(code, sh, sorted({v for did, tb in alias_doc.items() if did.startswith(code) for k, v in tb.items() if k == sh}))
             for code in alias for sh in alias[code]]
conflicts = [c for c in conflicts if len(c[2]) > 1 and c[1] not in ("公司", "本公司")]
print("同一简称在不同公告指向不同全称:", len(conflicts)); [print("   ", c) for c in conflicts[:8]]
print("alias entries per company:", {k: len(v) for k, v in alias.items()})

def canon(code, name, doc_id=None):
    s = n(name)
    if s in ("", "未说明"):
        return "未说明"
    table = {**alias[code], **alias_doc.get(doc_id, {})}   # filing-level definitions take priority
    for short, full in table.items():                      # "...LIMITED（香港阳光）" -> alias in parentheses
        if f"（{short}）" in s:
            return n(full)
    for short, full in sorted(table.items(), key=lambda x: -len(x[0])):
        if s == short or s == n(full):
            return n(full)
    for short, full in sorted(table.items(), key=lambda x: -len(x[1])):
        if n(full) in s:                                   # e.g. "苏宁易购集团股份有限公司（智易家经销商）"
            return n(full)
    return s
for f in facts:
    for k in ["担保方", "被担保方", "债权人", "反担保方"]:
        f[k + "_canon"] = canon(f["code"], f[k], f["doc_id"])
json.dump(facts, open(f"{WORK}/facts_{MODEL}.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)

# 2) known-fact recall (probes use short names; resolved through the alias table)
def has(code, date, **kw):
    for f in facts:
        if f["code"] != code or (date and f["date"] != date):
            continue
        ok = True
        for k, v in kw.items():
            target = canon(code, v, f["doc_id"]) if k.endswith("_canon") else v
            val = f[k]
            ok &= (n(target) in n(val)) if k.endswith("_canon") else bool(re.search(v, n(val)))
        if ok:
            return True
    return False
probes = [("密尔克卫 子公司→母公司 22,032", "603713", "2024-01-27", dict(金额="22,?032")),
          ("阳光 Posey", "300274", "2024-01-09", dict(债权人="Posey")), ("阳光 Ratts", "300274", "2024-01-09", dict(债权人="Ratts")),
          ("阳光 互保", "300274", "2024-02-23", dict(担保方_canon="智利阳光", 被担保方_canon="香港阳光")),
          ("零八一天源", "600839", "2024-05-07", dict(被担保方_canon="零八一天源")),
          ("戴尔 16亿→12亿", "600839", "2024-02-02", dict(债权人="戴尔")), ("戴尔 12亿→5亿", "600839", "2024-08-02", dict(债权人="戴尔")),
          ("苏宁 第四期", "600839", "2024-01-24", dict(金额="4,?080")), ("苏宁 第五期", "600839", "2024-05-07", dict(金额="4,?080|20,?390")),
          ("苏宁 第六期", "600839", "2024-08-01", dict(金额="4,?075")), ("苏宁 第七期", "600839", "2024-11-02", dict(金额="4,?080")),
          ("香港长虹 汇丰展期", "600839", "2024-03-02", dict(债权人="汇丰", 被担保方_canon="香港长虹")),
          ("香港长虹 华夏", "600839", "2024-03-02", dict(债权人="华夏", 被担保方_canon="香港长虹")),
          ("香港长虹 工银亚洲", "600839", "2024-05-07", dict(债权人="工商银行（亚洲）|工银亚洲", 被担保方_canon="香港长虹")),
          ("香港长虹 东莞", "600839", "2024-06-04", dict(债权人="东莞", 被担保方_canon="香港长虹")),
          ("中信成都 零八一集团", "600839", "2024-06-04", dict(债权人="中信", 被担保方_canon="零八一集团")),
          ("中信广州 香港长虹", "600839", "2024-09-03", dict(债权人="中信", 被担保方_canon="香港长虹")),
          ("海康 Hikrobot", "002415", "2024-11-26", dict(被担保方="Hikrobot|海康机器人欧洲")),
          ("华统 华昇牧业", "002840", "2024-01-03", dict(被担保方_canon="华昇牧业")),
          ("博世科 调剂9,000", "300422", "2024-12-20", dict(事项类型="额度调剂", 金额="9,?000")),
          ("英科 安徽凯泽 3,000", "300677", "2024-01-12", dict(被担保方_canon="安徽凯泽")),
          ("南钢 南钢国贸", "600282", "2024-02-28", dict(被担保方_canon="南钢国贸"))]
miss = [p[0] for p in probes if not has(p[1], p[2], **p[3])]
print(f"(a) 已知事实召回 {len(probes)-len(miss)}/{len(probes)}  漏: {miss}")

# 3) self-reported counts: "为全资子公司香港长虹提供N笔担保" in 长虹 monthly notices
cn = {"一": 1, "两": 2, "二": 2, "三": 3, "四": 4, "五": 5}
hk = canon("600839", "香港长虹")   # 香港长虹 is defined identically in every 长虹 filing
bad = 0
print("(b) 长虹自报笔数 vs 抽取（被担保方=香港长虹，新签/展期变更）:")
for d in sorted([d for d in docs if d["code"] == "600839"], key=lambda x: x["date"]):
    m = re.search(r"为全资子公司香港长虹提供(.)笔担保", n(d["text"]))
    if not m:
        continue
    k = sum(1 for f in facts if f["doc_id"] == d["doc_id"] and f["被担保方_canon"] == hk and f["事项类型"] in ("新签", "展期变更"))
    flag = "" if cn.get(m.group(1)) == k else "  <-- 不一致"
    bad += bool(flag)
    print(f"   {d['date']} 自报 {cn.get(m.group(1))} 抽取 {k}{flag}")
print("   不一致", bad)
