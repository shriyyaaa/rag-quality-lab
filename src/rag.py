"""
Retrieve -> build prompt -> generate an answer with citations.

Usage:
  python -m src.rag "Who did Edward make archbishop of Canterbury?"
  python -m src.rag "..." --method bm25 -k 3
"""
import argparse
import re

from src.llm import GEN_MODEL, chat
from src.retrieve import Retriever

ABSTAIN = "I don't know based on the provided documents."

SYSTEM = "You are a careful assistant that answers strictly from the provided context."

# v1 used a real chunk id ([normans__015]) as the citation example, and the model copied it
# into 15 of 63 answers. The example below is deliberately not a real id.
PROMPTS = {
    "base": """Answer the question using ONLY the context below.

Rules:
- Keep the answer short (one to three sentences).
- After each sentence, cite the id of the chunk it came from, exactly as written in the square
  brackets at the start of that chunk.
- If the context does not contain the answer, reply with exactly: {abstain}
- Do not use outside knowledge.

Context:
{context}

Question: {question}
Answer:""",
    # "strict" adds the fixes suggested by the v1 failure analysis
    "strict": """Answer the question using ONLY the context below.

Rules:
- Keep the answer short (one to three sentences).
- After each sentence, cite the id of the chunk it came from, exactly as written in the square
  brackets at the start of that chunk.
- Before answering, check that every detail in the question (names, dates, places, words like
  "all" or "first") matches the context. If the question assumes something the context does not
  say, reply with exactly: {abstain}
- If the answer needs a calculation, write the calculation out (e.g. 1890 - 1636 = 254).
- If the context does not contain the answer, reply with exactly: {abstain}
- Do not use outside knowledge.

Context:
{context}

Question: {question}
Answer:""",
}


def format_context(retriever, chunk_ids):
    return "\n\n".join(f"[{cid}] ({retriever.by_id[cid]['title']})\n{retriever.by_id[cid]['text']}" for cid in chunk_ids)


CITATION_GROUP = re.compile(r"\[([^\[\]]+)\]")
CHUNK_ID = re.compile(r"^[a-z0-9_]+__\d{3}$")
IDK = ("i don't know", "i do not know", "i dont know")
HEDGE = re.compile(r"not (mentioned|stated|specified|provided)|does not (mention|say|state|specify|provide|contain)")


TITLE_TAG = re.compile(r"\(\s*[^\s()]*_[^\s()]*(?:\([^\s()]*\))?\s*\)")  # e.g. (Black_Death), (Jacksonville,_Florida): copied context headers


def strip_citations(answer: str) -> str:
    return " ".join(TITLE_TAG.sub(" ", CITATION_GROUP.sub(" ", answer)).split())


def abstention_type(answer: str) -> str:
    """'none' | 'full' (only a refusal) | 'mixed' (gives an answer AND says it doesn't know)."""
    text = strip_citations(answer).lower().replace("\u2019", "'")
    pos = min((text.find(p) for p in IDK if p in text), default=-1)
    if pos == -1:
        return "none"
    if pos < 40 or HEDGE.search(text[:pos]):  # e.g. "...the leader is not mentioned. I don't know..."
        return "full"
    return "mixed"


def cited_ids(answer: str):
    """Handles [a__001], [A__001], and [a__001, b__002]."""
    ids = []
    for group in CITATION_GROUP.findall(answer):
        for part in group.split(","):
            part = part.strip().lower()
            if CHUNK_ID.match(part):
                ids.append(part)
    return ids


class RAG:
    def __init__(self, retriever: Retriever | None = None, gen_model: str = GEN_MODEL, prompt: str = "base"):
        self.retriever = retriever or Retriever()
        self.gen_model = gen_model
        self.prompt = PROMPTS[prompt]

    def ask(self, question: str, method: str = "hybrid", k: int = 5) -> dict:
        hits = self.retriever.search(question, method, k=k)
        ids = [cid for cid, _ in hits]
        context = format_context(self.retriever, ids)
        answer = chat(self.prompt.format(abstain=ABSTAIN, context=context, question=question),
                      self.gen_model, system=SYSTEM).strip()
        kind = abstention_type(answer)
        return {"question": question, "answer": answer, "retrieved": ids, "context": context,
                "abstained": kind == "full", "abstention_type": kind, "cited": cited_ids(answer)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("question")
    ap.add_argument("--method", default="hybrid", choices=["bm25", "dense", "hybrid"])
    ap.add_argument("-k", type=int, default=5)
    ap.add_argument("--prompt", default="base", choices=list(PROMPTS))
    args = ap.parse_args()

    rag = RAG(Retriever(use_dense=args.method != "bm25"), prompt=args.prompt)
    out = rag.ask(args.question, args.method, args.k)
    print("Retrieved:", ", ".join(out["retrieved"]))
    print("\nAnswer:", out["answer"])


if __name__ == "__main__":
    main()
