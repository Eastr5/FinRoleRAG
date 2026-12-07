"""Step 10: full-text LLM extraction of every guarantee event per announcement (recall-oriented).

Each event must carry a verbatim quote; quotes are verified against the announcement text
(whitespace-insensitive). Events whose quote cannot be found are kept but flagged.

Usage: python -X utf8 s10_extract_facts.py <work_dir> <repo_root> [model]
Output: work/facts_<model>.json  (one record per event)
"""
from __future__ import annotations

import asyncio
import json
import os
import re
import sys
from pathlib import Path

WORK, REPO = Path(sys.argv[1]), Path(sys.argv[2])
MODEL = sys.argv[3] if len(sys.argv) > 3 else "deepseek-v4-flash"

PROMPT = """你是上市公司担保公告的信息抽取员。请把下面这份公告中描述的**每一笔**担保相关事项逐条列出，宁可多列，不要遗漏。
包括：新签担保、担保展期或变更（如额度调整）、担保额度预计（年度预计表中的每一行）、额度调剂、担保代偿及代偿款偿还、担保解除。
同一笔事项在公告摘要和正文重复出现时只列一次。

公告：{company}（{code}）{date}《{title}》
---
{text}
---

请只输出一个 JSON 数组，每个元素格式如下（字段没有写明就填 "未说明"）：
{{"事项类型": "新签|展期变更|额度预计|额度调剂|代偿还款|解除|其他",
  "发生日期": "原文日期或未说明",
  "担保方": "", "被担保方": "", "债权人": "", "反担保方": "",
  "金额": "原文金额（含单位和币种）", "担保方式": "",
  "原文": "支持这一条的原文句子，逐字摘录，不超过150字"}}"""


MAX_CHARS = int(os.environ.get("MAX_CHARS", "30000"))      # longer filings are split at sentence ends


def split_text(text: str) -> list[str]:
    if len(text) <= MAX_CHARS:
        return [text]
    parts, buf = [], ""
    for sent in re.split(r"(?<=[。；])", text):
        if buf and len(buf) + len(sent) > MAX_CHARS:
            parts.append(buf); buf = ""
        buf += sent
    return parts + ([buf] if buf else [])


def norm(s: str) -> str:
    return re.sub(r"\s+", "", str(s))


def parse_array(raw: str):
    m = re.search(r"\[.*\]", raw, re.S)
    if not m:
        return None
    try:
        arr = json.loads(m.group(0))
        return [x for x in arr if isinstance(x, dict)]
    except json.JSONDecodeError:
        return None


async def main():
    sys.path.insert(0, str(REPO))
    from finrolerag.config.paths import load_env
    load_env(REPO / ".env")
    from finrolerag.llm.client import call_llm_with_retry

    docs = json.loads((WORK / "docs_text.json").read_text(encoding="utf-8"))
    sem = asyncio.Semaphore(int(os.environ.get("SEM", "8")))
    done = [0]

    async def part(d, text, tag):
        prompt = PROMPT.format(company=d["company"], code=d["code"], date=d["date"], title=d["title"] + tag, text=text)
        raw = ""
        async with sem:
            for attempt in range(3):
                try:
                    raw = await call_llm_with_retry(prompt, temperature=0.0, preferred_model=MODEL)
                except Exception as exc:  # noqa: BLE001  one bad filing must not sink the whole run
                    raw = f"ERROR {exc}"
                    continue
                arr = parse_array(raw)
                if arr is not None:
                    return arr, None
        return [], raw[:300]

    # resume cache: one JSON line per finished filing, so an interrupted run loses nothing
    cache_path = WORK / f"s10_cache_{MODEL}.jsonl"
    cached = {}
    if cache_path.exists():
        for line in cache_path.read_text(encoding="utf-8").splitlines():
            rec = json.loads(line)
            if rec["err"] is None:
                cached[rec["doc_id"]] = rec["events"]
    print(f"resume: {len(cached)} filings already done", flush=True)
    cache_f = open(cache_path, "a", encoding="utf-8")

    async def one(d):
        if d["doc_id"] in cached:
            return d, cached[d["doc_id"]], None
        d_out = await extract(d)
        cache_f.write(json.dumps({"doc_id": d["doc_id"], "events": d_out[1], "err": d_out[2]}, ensure_ascii=False) + "\n")
        cache_f.flush()
        return d_out

    async def extract(d):
        text = re.sub(r"\s*\n\s*", "", d["text"])
        parts = split_text(text)
        tags = [""] if len(parts) == 1 else [f"（节选第{i + 1}/{len(parts)}部分）" for i in range(len(parts))]
        outs = await asyncio.gather(*(part(d, t, g) for t, g in zip(parts, tags)))
        done[0] += 1
        if done[0] % 25 == 0:
            print(f"[progress] {done[0]}/{len(docs)} filings", flush=True)
        errs = [e for _, e in outs if e is not None]
        return d, [ev for arr, _ in outs for ev in arr], (errs[0] if errs else None)

    results = await asyncio.gather(*(one(d) for d in docs))
    facts, failed = [], []
    for d, arr, err in results:
        if err is not None:
            failed.append(d["doc_id"])
        tn = norm(d["text"])
        for k, ev in enumerate(arr):
            q = norm(ev.get("原文", ""))
            # allow small edits: accept if the quote or its first/last 25 chars are found verbatim
            verified = bool(q) and (q in tn or (len(q) > 50 and q[:25] in tn and q[-25:] in tn))
            facts.append({"fact_id": f"{d['doc_id']}_f{k:02d}", "doc_id": d["doc_id"], "code": d["code"],
                          "company": d["company"], "date": d["date"], "title": d["title"],
                          **{f: ev.get(f, "未说明") for f in
                             ["事项类型", "发生日期", "担保方", "被担保方", "债权人", "反担保方", "金额", "担保方式", "原文"]},
                          "quote_verified": verified})
    (WORK / f"facts_{MODEL}.json").write_text(json.dumps(facts, ensure_ascii=False, indent=1), encoding="utf-8")
    from collections import Counter
    print(f"docs {len(docs)}  failed {len(failed)} {failed[:5]}")
    print(f"facts {len(facts)}  quote verified {sum(f['quote_verified'] for f in facts)}")
    print(Counter(f["事项类型"] for f in facts))
    print(Counter(f["company"] for f in facts))


if __name__ == "__main__":
    asyncio.run(main())
