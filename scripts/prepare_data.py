"""
Turn the SQuAD v2 validation split into a RAG corpus + eval set.

Outputs (relative to --out, default "data"):
  raw/<doc_id>.txt          one file per Wikipedia article (paragraphs separated by blank lines)
  chunks.jsonl              one line per paragraph: chunk_id, doc_id, title, text
  eval/questions.jsonl      sampled eval questions with gold doc/chunk ids
  sources.csv               attribution + license for every document

Usage:
  python scripts/prepare_data.py --parquet data/squad_v2/squad_v2/validation-00000-of-00001.parquet
"""
import argparse
import csv
import json
import random
import re
from pathlib import Path

import pandas as pd


def slugify(title: str) -> str:
    s = re.sub(r"[^A-Za-z0-9]+", "_", title).strip("_").lower()
    return s or "doc"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet", required=True, help="path to validation-00000-of-00001.parquet")
    ap.add_argument("--out", default="data")
    ap.add_argument("--n-docs", type=int, default=30, help="number of articles to keep (validation has 35)")
    ap.add_argument("--n-answerable", type=int, default=35)
    ap.add_argument("--n-unanswerable", type=int, default=10)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    out = Path(args.out)
    (out / "raw").mkdir(parents=True, exist_ok=True)
    (out / "eval").mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(args.parquet)
    print(f"Loaded {len(df):,} rows, {df['title'].nunique()} articles")

    # Keep articles in the order they appear, take the first n
    titles = list(dict.fromkeys(df["title"]))[: args.n_docs]
    df = df[df["title"].isin(titles)].copy()

    # ---- Build chunks: each unique paragraph (context) = one chunk ----
    chunks = []
    context_to_chunk = {}
    for title in titles:
        doc_id = slugify(title)
        contexts = list(dict.fromkeys(df.loc[df["title"] == title, "context"]))
        for i, ctx in enumerate(contexts):
            chunk_id = f"{doc_id}__{i:03d}"
            context_to_chunk[ctx] = chunk_id
            chunks.append({"chunk_id": chunk_id, "doc_id": doc_id, "title": title, "text": ctx})
        (out / "raw" / f"{doc_id}.txt").write_text(
            f"# {title}\n\n" + "\n\n".join(contexts) + "\n", encoding="utf-8"
        )

    with open(out / "chunks.jsonl", "w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")

    # ---- Sample questions, spread across articles ----
    df["chunk_id"] = df["context"].map(context_to_chunk)
    df["doc_id"] = df["title"].map(slugify)
    df["answer_texts"] = df["answers"].map(lambda a: list(dict.fromkeys(a["text"])) if a is not None else [])
    df["answerable"] = df["answer_texts"].map(len) > 0

    def spread_sample(pool: pd.DataFrame, n: int) -> pd.DataFrame:
        """Round-robin over articles so no single article dominates."""
        by_doc = {d: g.sample(frac=1, random_state=rng.randint(0, 10**9)) for d, g in pool.groupby("doc_id")}
        docs = sorted(by_doc)
        rng.shuffle(docs)
        picked, idx = [], 0
        while len(picked) < n and any(len(g) > idx for g in by_doc.values()):
            for d in docs:
                if len(picked) >= n:
                    break
                if len(by_doc[d]) > idx:
                    picked.append(by_doc[d].iloc[idx])
            idx += 1
        return pd.DataFrame(picked)

    ans = spread_sample(df[df["answerable"]], args.n_answerable)
    unans = spread_sample(df[~df["answerable"]], args.n_unanswerable)

    questions = []
    for _, r in pd.concat([ans, unans]).iterrows():
        questions.append({
            "id": f"sq_{len(questions) + 1:03d}",
            "question": r["question"],
            "answerable": bool(r["answerable"]),
            # For unanswerable questions, gold ids point to the paragraph the question was
            # written against (useful for analysis) but should be EXCLUDED from hit-rate.
            "gold_doc_ids": [r["doc_id"]],
            "gold_chunk_ids": [r["chunk_id"]],
            "reference_answers": r["answer_texts"],
            "type": "squad_answerable" if r["answerable"] else "squad_unanswerable",
            "source": "squad_v2",
            "squad_id": r["id"],
        })

    with open(out / "eval" / "questions.jsonl", "w", encoding="utf-8") as f:
        for q in questions:
            f.write(json.dumps(q, ensure_ascii=False) + "\n")

    # ---- Attribution ----
    with open(out / "sources.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["doc_id", "title", "source", "license"])
        for t in titles:
            w.writerow([slugify(t), t,
                        f"https://en.wikipedia.org/wiki/{t.replace(' ', '_')} (via SQuAD v2.0)",
                        "CC BY-SA 4.0"])

    print(f"Docs:      {len(titles)}  -> {out / 'raw'}")
    print(f"Chunks:    {len(chunks)}  -> {out / 'chunks.jsonl'}")
    print(f"Questions: {len(questions)} ({len(ans)} answerable, {len(unans)} unanswerable)"
          f"  -> {out / 'eval' / 'questions.jsonl'}")


if __name__ == "__main__":
    main()
