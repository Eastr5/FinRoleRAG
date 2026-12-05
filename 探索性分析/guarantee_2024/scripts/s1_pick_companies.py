"""Step 1: pick pilot companies with many 2024 guarantee announcements (cninfo)."""
import sys, time, json, re
import akshare as ak
out = sys.argv[1]
g = ak.stock_cg_guarantee_cninfo(symbol="全部", start_date="20240101", end_date="20241231")
g = g[(g["担保笔数"] >= 12) & (g["担保笔数"] <= 80)].sort_values("担保笔数", ascending=False)
print("candidates", len(g))
rows = []
for _, r in g.head(60).iterrows():
    code = str(r["证券代码"]).zfill(6)
    try:
        df = ak.stock_zh_a_disclosure_report_cninfo(symbol=code, market="沪深京", keyword="担保",
                                                   start_date="20240101", end_date="20241231")
    except Exception as e:
        print("ERR", code, repr(e)[:120]); continue
    titles = [re.sub(r"<[^>]+>", "", t) for t in df["公告标题"].tolist()]
    n_prog = sum("担保" in t and "进展" in t for t in titles)
    n_quota = sum("担保" in t and ("额度" in t or "预计" in t) for t in titles)
    rows.append(dict(code=code, name=r["证券简称"], n_guar=int(r["担保笔数"]), ratio=float(r["担保金融占净资产比例"] or 0),
                     n_ann=len(titles), n_prog=n_prog, n_quota=n_quota))
    print(rows[-1], flush=True)
    time.sleep(0.6)
json.dump(rows, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
