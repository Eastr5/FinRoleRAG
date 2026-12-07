"""Step 2: list and download 2024 guarantee-related announcements (PDF) for pilot companies."""
import sys, time, json, re, pathlib, requests
import akshare as ak
CODES = {"002415": "海康威视", "300677": "英科医疗", "603713": "密尔克卫", "600839": "四川长虹",
         "600282": "南钢股份", "300274": "阳光电源", "002840": "华统股份", "300422": "博世科"}
pdf_dir, meta_out = pathlib.Path(sys.argv[1]), sys.argv[2]
if len(sys.argv) > 3:                                   # optional JSON {code: name}; appends to an existing meta file
    CODES = json.load(open(sys.argv[3], encoding="utf-8"))
meta = json.load(open(meta_out, encoding="utf-8")) if pathlib.Path(meta_out).exists() and len(sys.argv) > 3 else []
seen_ids = {m["doc_id"] for m in meta}
for code, name in CODES.items():
    df = ak.stock_zh_a_disclosure_report_cninfo(symbol=code, market="沪深京", keyword="担保",
                                               start_date="20240101", end_date="20241231")
    for _, r in df.iterrows():
        title = re.sub(r"<[^>]+>", "", r["公告标题"])
        if "担保" not in title:
            continue
        url = r["公告链接"]
        aid = re.search(r"announcementId=(\d+)", url).group(1)
        date = str(r["公告时间"])[:10]
        fn = pdf_dir / f"{code}_{date}_{aid}.pdf"
        if not fn.exists():
            resp = requests.get(f"http://static.cninfo.com.cn/finalpage/{date}/{aid}.PDF", timeout=30)
            if resp.status_code != 200 or not resp.content.startswith(b"%PDF"):
                print("FAIL", code, date, title, resp.status_code); continue
            fn.write_bytes(resp.content); time.sleep(0.8)
        if f"{code}_{date}_{aid}" in seen_ids:
            continue
        seen_ids.add(f"{code}_{date}_{aid}")
        meta.append(dict(doc_id=f"{code}_{date}_{aid}", code=code, company=name, date=date, title=title,
                         url=url, pdf=fn.name))
    print(code, name, sum(m["code"] == code for m in meta), flush=True)
json.dump(meta, open(meta_out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("total", len(meta))
