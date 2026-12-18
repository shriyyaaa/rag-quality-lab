"""
Embed every chunk once and save the vectors to index/.

Usage:
  python -m src.ingest
  python -m src.ingest --model sentence-transformers/all-MiniLM-L6-v2
"""
import argparse
import json

import numpy as np

from src.common import DEFAULT_EMBED_MODEL, INDEX, load_chunks


def model_slug(name: str) -> str:
    return name.replace("/", "__")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_EMBED_MODEL)
    ap.add_argument("--batch-size", type=int, default=32)
    args = ap.parse_args()

    from sentence_transformers import SentenceTransformer

    chunks = load_chunks()
    texts = [f"{c['title']}. {c['text']}" for c in chunks]  # prepend title: helps context-poor paragraphs
    print(f"Embedding {len(texts)} chunks with {args.model} (first run downloads the model)...")

    model = SentenceTransformer(args.model)
    emb = model.encode(texts, batch_size=args.batch_size, normalize_embeddings=True,
                       show_progress_bar=True, convert_to_numpy=True).astype(np.float32)

    out = INDEX / model_slug(args.model)
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "embeddings.npy", emb)
    (out / "chunk_ids.json").write_text(json.dumps([c["chunk_id"] for c in chunks]), encoding="utf-8")
    print(f"Saved {emb.shape} -> {out}")


if __name__ == "__main__":
    main()
