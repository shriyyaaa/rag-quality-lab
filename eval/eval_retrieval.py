"""
Retrieval hit-rate evaluation (no LLM needed).

For every ANSWERABLE question, checks whether the gold chunk / gold doc is in the top-k.
Unanswerable questions are skipped here (they are scored later for abstention).

Writes:
  results/retrieval_results.md      the table for your README
  results/runs/retrieval_<method>.jsonl   per-question rankings for failure analysis

Usage:
  python -m eval.eval_retrieval                    # bm25, dense, hybrid
  python -m eval.eval_retrieval --methods bm25     # no embeddings needed
"""
import argparse
from collections import defaultdict

from src.common import DEFAULT_EMBED_MODEL, RESULTS, load_questions, write_jsonl
from src.retrieve import Retriever

KS = (1, 3, 5, 10)


def first_hit_rank(ranked_ids, gold):
    for i, x in enumerate(ranked_ids, 1):
        if x in gold:
            return i
    return None


def summarize(rows, level):
    n = len(rows)
    if n == 0:
        return {}
    ranks = [r[f"{level}_rank"] for r in rows]
    out = {f"Hit@{k}": sum(1 for x in ranks if x and x <= k) / n for k in KS}
    out["MRR"] = sum(1 / x for x in ranks if x) / n
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", nargs="+", default=["bm25", "dense", "hybrid"])
    ap.add_argument("--model", default=DEFAULT_EMBED_MODEL)
    args = ap.parse_args()

    questions = [q for q in load_questions() if q.get("answerable", True)]
    retriever = Retriever(args.model, use_dense=any(m != "bm25" for m in args.methods))
    kmax = max(KS)

    table = []
    by_type = defaultdict(dict)
    for method in args.methods:
        rows = []
        for q in questions:
            ranked = [cid for cid, _ in retriever.search(q["question"], method, k=kmax)]
            ranked_docs = list(dict.fromkeys(retriever.by_id[c]["doc_id"] for c in ranked))
            rows.append({
                "id": q["id"], "type": q.get("type"), "question": q["question"],
                "gold_chunk_ids": q["gold_chunk_ids"], "retrieved": ranked,
                "chunk_rank": first_hit_rank(ranked, set(q["gold_chunk_ids"])),
                "doc_rank": first_hit_rank(ranked_docs, set(q["gold_doc_ids"])),
                "requires_all_gold": q.get("requires_all_gold", False),
                # for multi-hop: did we get ALL gold chunks in the top 5?
                "all_gold_in_top5": all(g in ranked[:5] for g in q["gold_chunk_ids"]),
            })
        write_jsonl(RESULTS / "runs" / f"retrieval_{method}.jsonl", rows)

        for level in ("chunk", "doc"):
            table.append({"Method": method, "Level": level, **summarize(rows, level)})
        types = defaultdict(list)
        for r in rows:
            types[r["type"]].append(r)
        for t, rs in types.items():
            by_type[t][method] = (summarize(rs, "chunk")["Hit@5"], len(rs))
        multi = [r for r in rows if r["requires_all_gold"]]
        if multi:
            by_type["multi_hop (ALL gold in top 5)"][method] = (
                sum(r["all_gold_in_top5"] for r in multi) / len(multi), len(multi))

    # ---- markdown output ----
    cols = ["Method", "Level"] + [f"Hit@{k}" for k in KS] + ["MRR"]
    lines = [f"## Retrieval results ({len(questions)} answerable questions, embed model: `{args.model}`)", "",
             "| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for row in table:
        lines.append("| " + " | ".join(row[c] if isinstance(row[c], str) else f"{row[c]:.3f}" for c in cols) + " |")

    lines += ["", "### Chunk-level Hit@5 by question type", "",
              "| Type | n | " + " | ".join(args.methods) + " |", "|" + "---|" * (len(args.methods) + 2)]
    for t, d in sorted(by_type.items()):
        n = next(iter(d.values()))[1]
        lines.append(f"| {t} | {n} | " + " | ".join(f"{d[m][0]:.3f}" for m in args.methods) + " |")

    md = "\n".join(lines) + "\n"
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "retrieval_results.md").write_text(md, encoding="utf-8")
    print(md)
    print(f"Per-question rankings: {RESULTS / 'runs'}")


if __name__ == "__main__":
    main()
