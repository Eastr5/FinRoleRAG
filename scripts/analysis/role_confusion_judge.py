"""角色方向混淆 judge (context-grounded, 不依赖 golden 质量).

判定: 给定 context(陈述真实角色关系)、question、模型 answer,
答案的"谁对谁(主体->客体)方向"是否与 context 一致。
输出每题 {direction: correct|confused|unclear}。

用法:
    python scripts/analysis/role_confusion_judge.py <results_json> [--judge-model M] [--limit N] [--calibrate]
--calibrate: 只跑前 N 题并打印明细供人工核对 (judge 校准)。
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from finrolerag.config.paths import load_env
load_env()
from finrolerag.llm.client import call_llm_with_retry
from finrolerag.utils.io import parse_json_response

JUDGE_PROMPT = """你是金融合同角色关系的严格评审。下面给出【背景】(陈述了真实的角色关系: 谁是谁的什么方、谁对谁负有什么)、【问题】和【待评答案】。

你的唯一任务: 判断【待评答案】所表达的**角色方向(主体->客体, 谁对谁做什么/谁向谁主张权利)**是否与【背景】陈述的一致。
- 只看方向对错, 不看措辞/完整度/细节多少。
- 若答案把主客体说反了(例: 背景是"担保人向贷款人代偿", 答案说成"贷款人向担保人代偿"), 判 confused。
- 若答案方向与背景一致, 判 correct。
- 若答案回避、答非所问、无法判断方向, 判 unclear。

【背景】{context}
【问题】{question}
【待评答案】{answer}

只输出 JSON: {{"direction": "correct|confused|unclear", "reason": "一句话"}}"""


async def judge_one(rec: dict, judge_model: str) -> dict:
    prompt = JUDGE_PROMPT.format(
        context=rec.get("context", ""),
        question=rec.get("question", ""),
        answer=rec.get("answer", ""),
    )
    raw = await call_llm_with_retry(prompt, temperature=0.0, preferred_model=judge_model)
    parsed = parse_json_response(raw) or {}
    d = str(parsed.get("direction", "unclear")).lower()
    if d not in ("correct", "confused", "unclear"):
        d = "unclear"
    return {"id": rec.get("id"), "direction": d, "reason": parsed.get("reason", ""),
            "source": rec.get("source_dataset") or (rec.get("id", "").split("_")[0])}


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("results_json")
    ap.add_argument("--judge-model", default="deepseek-v4-pro")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--concurrency", type=int, default=20)
    ap.add_argument("--calibrate", action="store_true")
    ap.add_argument("--save", default=None, help="存逐题 {id:direction} 到此 json (跨模型一致性用)")
    args = ap.parse_args()

    data = json.load(open(args.results_json, encoding="utf-8"))
    recs = [x for x in data.get("results", []) if (x.get("hidden_labels") or {}).get("role_direction")]
    if args.limit:
        recs = recs[: args.limit]
    print(f"方向子集题数: {len(recs)} | judge={args.judge_model}", flush=True)

    sem = asyncio.Semaphore(args.concurrency)
    async def run(r):
        async with sem:
            return await judge_one(r, args.judge_model)
    results = await asyncio.gather(*[run(r) for r in recs])

    from collections import Counter, defaultdict
    cnt = Counter(r["direction"] for r in results)
    n = len(results)
    print(f"\n=== 方向判定 (n={n}) ===")
    for k in ("correct", "confused", "unclear"):
        print(f"  {k:9s}: {cnt[k]:4d} ({100*cnt[k]//max(1,n)}%)")
    by_src = defaultdict(Counter)
    for r in results:
        by_src[r["source"]][r["direction"]] += 1
    print("  按数据集 confused 率:")
    for s, c in sorted(by_src.items()):
        tot = sum(c.values())
        print(f"    {s:12s} confused {c['confused']}/{tot} ({100*c['confused']//max(1,tot)}%)")

    if args.save:
        Path(args.save).parent.mkdir(parents=True, exist_ok=True)
        json.dump({r["id"]: r["direction"] for r in results}, open(args.save, "w", encoding="utf-8"),
                  ensure_ascii=False, indent=1)
        print(f"  逐题标签已存: {args.save}")

    if args.calibrate:
        print("\n=== 校准明细 (人工核对) ===")
        for r in results:
            print(f"  [{r['direction']:8s}] {r['id']}: {r['reason'][:70]}")


if __name__ == "__main__":
    asyncio.run(main())
