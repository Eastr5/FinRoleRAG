"""Golden 答案自动一致性筛查 (LLM 辅助, 非人工验证).

对每题: 给定 context + question + golden_answer, 判 golden 是否
(a) 与 context 陈述的事实/角色关系矛盾, (b) 答非所问。
输出 ok/suspicious + 可疑清单 + 按数据集可疑率。

诚实定位: 这是"自动化一致性筛查", 不替代人工校验; 论文如此措辞。

用法: python scripts/analysis/golden_screen.py <results_or_dataset_json> [--judge-model M] [--limit N]
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from finrolerag.config.paths import load_env
load_env()
from finrolerag.llm.client import call_llm_with_retry
from finrolerag.utils.io import parse_json_response

PROMPT = """你是金融合同标注质检员。给定【背景】(陈述事实与角色关系)、【问题】、【标准答案】。
判断【标准答案】是否同时满足: (1) 与背景陈述不矛盾(尤其角色方向: 谁对谁); (2) 确实回答了问题。
- 都满足 -> ok
- 与背景矛盾 / 角色方向反 / 答非所问 / 明显错误 -> suspicious

【背景】{context}
【问题】{question}
【标准答案】{golden}

只输出 JSON: {{"verdict": "ok|suspicious", "reason": "一句话"}}"""


async def screen_one(rec: dict, model: str) -> dict:
    prompt = PROMPT.format(context=rec.get("context", ""), question=rec.get("question", ""),
                           golden=rec.get("golden_answer", ""))
    raw = await call_llm_with_retry(prompt, temperature=0.0, preferred_model=model)
    p = parse_json_response(raw) or {}
    v = str(p.get("verdict", "ok")).lower()
    if v not in ("ok", "suspicious"):
        v = "ok"
    return {"id": rec.get("id"), "verdict": v, "reason": p.get("reason", ""),
            "source": rec.get("source_dataset") or rec.get("id", "").split("_")[0]}


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("input_json")
    ap.add_argument("--judge-model", default="deepseek-v4-pro")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--concurrency", type=int, default=30)
    args = ap.parse_args()

    data = json.load(open(args.input_json, encoding="utf-8"))
    recs = data.get("results", data if isinstance(data, list) else [])
    recs = [r for r in recs if r.get("golden_answer") and r.get("context")]
    if args.limit:
        recs = recs[: args.limit]
    print(f"筛查题数: {len(recs)} | judge={args.judge_model}", flush=True)

    sem = asyncio.Semaphore(args.concurrency)
    async def run(r):
        async with sem:
            return await screen_one(r, args.judge_model)
    res = await asyncio.gather(*[run(r) for r in recs])

    n = len(res)
    cnt = Counter(r["verdict"] for r in res)
    print(f"\n=== 自动一致性筛查 (n={n}) ===")
    print(f"  ok        : {cnt['ok']:4d} ({100*cnt['ok']//max(1,n)}%)")
    print(f"  suspicious: {cnt['suspicious']:4d} ({100*cnt['suspicious']//max(1,n)}%)")
    by = defaultdict(Counter)
    for r in res:
        by[r["source"]][r["verdict"]] += 1
    print("  按数据集 suspicious 率:")
    for s, c in sorted(by.items()):
        t = sum(c.values())
        print(f"    {s:12s} {c['suspicious']}/{t} ({100*c['suspicious']//max(1,t)}%)")
    out = ROOT / "results" / "phase4_closedbook" / "validation" / "golden_screen.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"\n可疑清单 (前20):")
    for r in [x for x in res if x["verdict"] == "suspicious"][:20]:
        print(f"  {r['id']}: {r['reason'][:75]}")
    print(f"\n完整结果: {out}")


if __name__ == "__main__":
    asyncio.run(main())
