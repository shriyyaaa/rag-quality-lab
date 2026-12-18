"""
End-to-end answer evaluation: faithfulness, correctness, abstention, citations.

Each config is "<method>:<k>", e.g. hybrid:5. Every LLM call is cached in cache/,
so you can stop with Ctrl+C and re-run; finished questions are not recomputed.

Usage:
  python -m eval.eval_answers --configs hybrid:5 --limit 5        # quick smoke test
  python -m eval.eval_answers --configs hybrid:5                  # one config, all questions
  python -m eval.eval_answers --configs bm25:3 dense:3 hybrid:3 hybrid:5

Writes:
  results/answer_results.md               summary table (one file per prompt: answer_results_<prompt>.md) (+ per-type breakdown)
  results/runs/answers_<method>_k<k>.jsonl   everything per question, for failure analysis
"""
import argparse
import re
import string
from collections import defaultdict

from tqdm import tqdm

from eval.judge import JUDGE_ERROR, extract_claims, judge_correct, verify_claims
from src.llm import LLM_FAILED
from src.common import RESULTS, load_questions, write_jsonl
from src.llm import GEN_MODEL, JUDGE_MODEL
from src.rag import RAG
from src.retrieve import Retriever


def normalize(s: str) -> str:
    s = s.lower().replace(",", "").replace("–", "-")
    s = "".join(ch for ch in s if ch not in set(string.punctuation) - {"-", "."})
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def string_match(answer, refs):
    """Whole-word match, so a reference of "66" does not match "166"."""
    a = normalize(answer)
    return any(normalize(r) and re.search(r"(?<![\w.])" + re.escape(normalize(r)) + r"(?![\w])", a) for r in refs)


def evaluate_one(rag, q, method, k):
    out = rag.ask(q["question"], method, k)
    if out["answer"] == LLM_FAILED:
        out.update(answer="", abstained=False, abstention_type="none", cited=[])
    row = {
        "generation_failed": out["answer"] == "",
        "id": q["id"], "type": q["type"], "question": q["question"], "answerable": q["answerable"],
        "reference_answers": q["reference_answers"], "gold_chunk_ids": q["gold_chunk_ids"],
        "retrieved": out["retrieved"], "answer": out["answer"], "abstained": out["abstained"],
        "abstention_type": out["abstention_type"],
        "cited": out["cited"], "note": q.get("note", ""),
    }
    gold = set(q["gold_chunk_ids"])
    row["retrieval_hit"] = bool(gold & set(out["retrieved"])) if gold else None
    row["citations_valid"] = bool(out["cited"]) and set(out["cited"]) <= set(out["retrieved"])

    if out["abstained"]:
        row.update(claims=[], faithfulness=None, hallucinated=False, claims_fallback=False)
    else:
        claims, row["claims_fallback"] = extract_claims(q["question"], out["answer"])
        verdicts = verify_claims(out["context"], claims)
        judged = [v for v in verdicts if v["verdict"] != JUDGE_ERROR]
        supported = sum(v["verdict"] == "SUPPORTED" for v in judged)
        row["claims"] = verdicts
        row["judge_error"] = len(judged) < len(verdicts)
        row["faithfulness"] = supported / len(judged) if judged else None
        row["hallucinated"] = any(v["verdict"] != "SUPPORTED" for v in judged) if judged else None

    if q["answerable"]:
        row["correct_match"] = string_match(out["answer"], q["reference_answers"])
        row["correct_judge"] = False if out["abstained"] else judge_correct(q["question"], q["reference_answers"], out["answer"])
    return row


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else float("nan")


def summarize(rows):
    ans = [r for r in rows if r["answerable"]]
    unans = [r for r in rows if not r["answerable"]]
    answered = [r for r in rows if not r["abstained"]]
    faithful_but_wrong = [r for r in ans if not r["abstained"] and r["faithfulness"] == 1.0 and r["correct_judge"] is False]
    return {
        "n": len(rows),
        "Retrieval hit": mean([float(r["retrieval_hit"]) for r in ans if r["retrieval_hit"] is not None]),
        "Correct (judge)": mean([float(r["correct_judge"]) for r in ans if r["correct_judge"] is not None]),
        "Correct (match)": mean([float(r["correct_match"]) for r in ans]),
        "Faithfulness": mean([r["faithfulness"] for r in answered]),
        "Halluc. rate": mean([float(r["hallucinated"]) for r in answered if r["hallucinated"] is not None]),
        "Abstain (unans.)": mean([float(r["abstained"]) for r in unans]),
        "False abstain": mean([float(r["abstained"]) for r in ans]),
        "Citations valid": mean([float(r["citations_valid"]) for r in answered]),
        "Mixed IDK": sum(r.get("abstention_type") == "mixed" for r in rows),
        "LLM errors": sum(bool(r.get("judge_error")) or r.get("generation_failed", False)
                          or (r["answerable"] and r.get("correct_judge") is None) for r in rows),
        "Faithful-but-wrong": len(faithful_but_wrong),
    }


def fmt(v):
    if isinstance(v, int):
        return str(v)
    return "–" if v != v else f"{v:.2f}"  # v != v catches NaN


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="+", default=["hybrid:5"])
    ap.add_argument("--prompt", default="base", choices=["base", "strict"])
    ap.add_argument("--limit", type=int, default=None, help="only the first N questions (for testing)")
    args = ap.parse_args()

    questions = load_questions()[: args.limit] if args.limit else load_questions()
    configs = [(c.split(":")[0], int(c.split(":")[1])) for c in args.configs]
    rag = RAG(Retriever(use_dense=any(m != "bm25" for m, _ in configs)), prompt=args.prompt)

    summaries, per_type = [], {}
    for method, k in configs:
        name = f"{method}_k{k}" + ("" if args.prompt == "base" else f"_{args.prompt}")
        rows = [evaluate_one(rag, q, method, k) for q in tqdm(questions, desc=name)]
        write_jsonl(RESULTS / "runs" / f"answers_{name}.jsonl", rows)
        summaries.append({"Config": f"{method}, k={k}, prompt={args.prompt}", **summarize(rows)})
        groups = defaultdict(list)
        for r in rows:
            groups[r["type"]].append(r)
        per_type[name] = {t: summarize(rs) for t, rs in groups.items()}

    cols = list(summaries[0].keys())
    lines = [f"## Answer quality (generator: `{GEN_MODEL}`, judge: `{JUDGE_MODEL}`)", "",
             "| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for s in summaries:
        lines.append("| " + " | ".join(s[c] if isinstance(s[c], str) else fmt(s[c]) for c in cols) + " |")
    lines += ["",
              "- **Correct**: answerable questions only. *Faithfulness*: share of claims supported by the retrieved context "
              "(answered questions only). *Halluc. rate*: answered questions with ≥1 unsupported claim.",
              "- **Abstain (unans.)**: higher is better. *False abstain*: said \"I don't know\" on an answerable question.",
              "- **Faithful-but-wrong**: every claim supported by the context, yet the answer is wrong.",
              "- **Mixed IDK**: answers that give an answer AND say \"I don't know\" (counted as answered).",
              "- **LLM errors**: questions where a model call looped and was skipped; excluded from the affected averages.", ""]

    tcols = ["n", "Retrieval hit", "Correct (judge)", "Faithfulness", "Abstain (unans.)", "False abstain"]
    for name, groups in per_type.items():
        lines += [f"### By question type: {name}", "", "| Type | " + " | ".join(tcols) + " |", "|" + "---|" * (len(tcols) + 1)]
        for t, s in sorted(groups.items()):
            lines.append(f"| {t} | " + " | ".join(fmt(s[c]) for c in tcols) + " |")
        lines.append("")

    md = "\n".join(lines)
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / f"answer_results_{args.prompt}.md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
