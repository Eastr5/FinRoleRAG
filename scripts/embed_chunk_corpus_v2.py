"""Pre-compute dense embeddings for Chunk Corpus v2 via SiliconFlow (BAAI/bge-m3).

Saves compact float32 matrix to `data/chunk_corpus_v2/chunks_v2_embeddings.npy`
plus metadata sidecar `chunks_v2_embeddings_meta.json`.

Fails fast on API authentication/balance errors (e.g., 401/402) rather than silently
writing zero vectors.

Usage:
    python scripts/embed_chunk_corpus_v2.py
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from finrolerag.config.llm import get_embedding_config
from finrolerag.config.paths import load_env
from finrolerag.eval.semantic import _get_embedding_client


def embed_corpus_v2(
    chunks_path: Path,
    output_npy: Path,
    *,
    batch_size: int = 32,
) -> dict:
    load_env()
    cfg = get_embedding_config()
    model = cfg["model"]
    if not cfg["api_key"]:
        raise RuntimeError("Missing EMBEDDING_API_KEY / SILICONFLOW_API_KEY in .env")

    payload = json.loads(chunks_path.read_text(encoding="utf-8"))
    chunks = payload["chunks"] if isinstance(payload, dict) else payload
    texts = [c["text"][:4000] for c in chunks]

    client = _get_embedding_client()
    # Fail-fast probe on first text
    probe = client.embeddings.create(model=model, input=[texts[0]])
    dim = len(probe.data[0].embedding)
    print(f"[embed_v2] Provider={cfg['base_url']} model={model} dim={dim} total={len(texts)}")

    vectors: list[list[float]] = []
    t0 = time.time()
    for start in range(0, len(texts), batch_size):
        batch = texts[start : start + batch_size]
        resp = client.embeddings.create(model=model, input=batch)
        # Preserve index ordering
        ordered = sorted(resp.data, key=lambda x: x.index)
        vectors.extend(item.embedding for item in ordered)
        done = min(start + batch_size, len(texts))
        if done % 160 == 0 or done == len(texts):
            print(f"  embedded {done}/{len(texts)} ({time.time() - t0:.1f}s)")

    arr = np.asarray(vectors, dtype=np.float32)
    assert arr.shape == (len(texts), dim), f"Shape mismatch: {arr.shape}"
    output_npy.parent.mkdir(parents=True, exist_ok=True)
    np.save(str(output_npy), arr)

    meta = {
        "chunks_file": chunks_path.name,
        "embeddings_file": output_npy.name,
        "model": model,
        "base_url": cfg["base_url"],
        "count": int(arr.shape[0]),
        "dim": int(arr.shape[1]),
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    meta_path = output_npy.with_name(output_npy.stem + "_meta.json")
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[embed_v2] Saved {output_npy} ({arr.nbytes / 1024 / 1024:.2f} MB)")
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description="Embed Chunk Corpus v2 with SiliconFlow BGE-M3")
    parser.add_argument(
        "--chunks-path",
        type=Path,
        default=PROJECT_ROOT / "data" / "chunk_corpus_v2" / "chunks_v2.json",
    )
    parser.add_argument(
        "--output-npy",
        type=Path,
        default=PROJECT_ROOT / "data" / "chunk_corpus_v2" / "chunks_v2_embeddings.npy",
    )
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    embed_corpus_v2(args.chunks_path, args.output_npy, batch_size=args.batch_size)


if __name__ == "__main__":
    main()
