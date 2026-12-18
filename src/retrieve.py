"""
Three retrievers over the same chunks:
  bm25   - keyword matching (rank_bm25)
  dense  - embedding cosine similarity (sentence-transformers, vectors from src.ingest)
  hybrid - reciprocal rank fusion of bm25 + dense

Quick test:
  python -m src.retrieve "Who did Edward make archbishop of Canterbury?" --method hybrid
"""
import argparse
import json
import re

import numpy as np
from rank_bm25 import BM25Okapi

from src.common import DEFAULT_EMBED_MODEL, INDEX, load_chunks

STOPWORDS = set("""a an the and or of to in on at for by with from as is are was were be been being
it its this that these those what which who whom whose when where why how did do does
has have had not no but if than then so such into about over after before""".split())

# bge models recommend this prefix on queries (not on passages)
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


def tokenize(text: str):
    return [t for t in re.findall(r"\w+", text.lower()) if t not in STOPWORDS]


class Retriever:
    def __init__(self, embed_model: str = DEFAULT_EMBED_MODEL, use_dense: bool = True):
        self.chunks = load_chunks()
        self.by_id = {c["chunk_id"]: c for c in self.chunks}
        self.ids = [c["chunk_id"] for c in self.chunks]
        self.bm25 = BM25Okapi([tokenize(f"{c['title']} {c['text']}") for c in self.chunks])

        self.embed_model_name = embed_model
        self.model = None
        self.emb = None
        if use_dense:
            folder = INDEX / embed_model.replace("/", "__")
            if not (folder / "embeddings.npy").exists():
                raise FileNotFoundError(f"No index at {folder}. Run: python -m src.ingest --model {embed_model}")
            saved_ids = json.loads((folder / "chunk_ids.json").read_text(encoding="utf-8"))
            if saved_ids != self.ids:
                raise RuntimeError("Index is out of date with data/chunks.jsonl. Re-run src.ingest.")
            self.emb = np.load(folder / "embeddings.npy")
            from sentence_transformers import SentenceTransformer
            self.model = SentenceTransformer(embed_model)

    # each method returns [(chunk_id, score), ...] best first
    def search_bm25(self, query: str, k: int = 5):
        scores = self.bm25.get_scores(tokenize(query))
        top = np.argsort(-scores)[:k]
        return [(self.ids[i], float(scores[i])) for i in top]

    def search_dense(self, query: str, k: int = 5):
        if self.model is None:
            raise RuntimeError("Dense retrieval disabled (use_dense=False).")
        q = BGE_QUERY_PREFIX + query if "bge" in self.embed_model_name.lower() else query
        qv = self.model.encode([q], normalize_embeddings=True, convert_to_numpy=True)[0]
        scores = self.emb @ qv
        top = np.argsort(-scores)[:k]
        return [(self.ids[i], float(scores[i])) for i in top]

    def search_hybrid(self, query: str, k: int = 5, pool: int = 50, rrf_k: int = 60):
        fused = {}
        for ranked in (self.search_bm25(query, pool), self.search_dense(query, pool)):
            for rank, (cid, _) in enumerate(ranked, start=1):
                fused[cid] = fused.get(cid, 0.0) + 1.0 / (rrf_k + rank)
        return sorted(fused.items(), key=lambda x: -x[1])[:k]

    def search(self, query: str, method: str = "hybrid", k: int = 5):
        return {"bm25": self.search_bm25, "dense": self.search_dense,
                "hybrid": self.search_hybrid}[method](query, k=k)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("query")
    ap.add_argument("--method", default="hybrid", choices=["bm25", "dense", "hybrid"])
    ap.add_argument("-k", type=int, default=5)
    ap.add_argument("--model", default=DEFAULT_EMBED_MODEL)
    args = ap.parse_args()

    r = Retriever(args.model, use_dense=args.method != "bm25")
    for rank, (cid, score) in enumerate(r.search(args.query, args.method, args.k), 1):
        print(f"{rank}. [{cid}] score={score:.4f}\n   {r.by_id[cid]['text'][:200]}...\n")


if __name__ == "__main__":
    main()
