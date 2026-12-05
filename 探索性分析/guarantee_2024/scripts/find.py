"""helper: find chunks containing all given phrases (whitespace-insensitive)."""
import sys, json, re
chunks = json.load(open(sys.argv[1], encoding="utf-8"))
norm = lambda s: re.sub(r"\s+", "", s)
terms = [norm(t) for t in sys.argv[2:]]
for c in chunks:
    tx = norm(c["text"])
    if all(t in tx for t in terms):
        i = tx.find(terms[0]); print(c["chunk_id"], c["date"], "|", tx[max(0, i-120): i+260]); print()
