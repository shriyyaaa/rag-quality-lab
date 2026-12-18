"""
Validate the faithfulness judge against YOUR labels.

Step 1 - export a sample of claims to label:
  python -m eval.judge_check export --run results/runs/answers_hybrid_k5.jsonl -n 30
Step 2 - open results/judge_validation.csv in Excel, fill the human_verdict column with
         SUPPORTED / CONTRADICTED / NOT_FOUND (read the context column), save as CSV.
Step 3 - score agreement:
  python -m eval.judge_check score
"""
import argparse
import csv
import random
from collections import Counter

from src.common import RESULTS, read_jsonl
from src.retrieve import Retriever

CSV_PATH = RESULTS / "judge_validation.csv"


def export(run, n, seed):
    rows = read_jsonl(run)
    retriever = Retriever(use_dense=False)
    items = []
    for r in rows:
        for c in r.get("claims", []):
            context = "\n\n".join(f"[{cid}] {retriever.by_id[cid]['text']}" for cid in r["retrieved"])
            items.append([r["id"], r["question"], c["claim"], c["verdict"], "", context])
    random.Random(seed).shuffle(items)
    # put unsupported claims first so the rare cases are represented
    items.sort(key=lambda x: x[3] == "SUPPORTED")
    items = items[:n]
    random.Random(seed).shuffle(items)
    with open(CSV_PATH, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["id", "question", "claim", "judge_verdict", "human_verdict", "context"])
        w.writerows(items)
    print(f"Wrote {len(items)} claims to {CSV_PATH}. Fill in human_verdict, then run: python -m eval.judge_check score")


def score():
    with open(CSV_PATH, encoding="utf-8-sig") as f:
        rows = [r for r in csv.DictReader(f) if r["human_verdict"].strip()]
    if not rows:
        print("No human_verdict values filled in yet.")
        return
    norm = lambda v: v.strip().upper().replace(" ", "_")
    agree = sum(norm(r["judge_verdict"]) == norm(r["human_verdict"]) for r in rows)
    # binary view: SUPPORTED vs not
    bin_agree = sum((norm(r["judge_verdict"]) == "SUPPORTED") == (norm(r["human_verdict"]) == "SUPPORTED") for r in rows)
    pairs = Counter((norm(r["human_verdict"]), norm(r["judge_verdict"])) for r in rows)
    md = [f"## Judge validation ({len(rows)} hand-labelled claims)", "",
          f"- Exact agreement (3 labels): **{agree / len(rows):.0%}**",
          f"- Agreement on supported vs not supported: **{bin_agree / len(rows):.0%}**", "",
          "| Human \\ Judge | " + " | ".join(l for l in ("SUPPORTED", "CONTRADICTED", "NOT_FOUND")) + " |", "|---|---|---|---|"]
    for h in ("SUPPORTED", "CONTRADICTED", "NOT_FOUND"):
        md.append(f"| {h} | " + " | ".join(str(pairs[(h, j)]) for j in ("SUPPORTED", "CONTRADICTED", "NOT_FOUND")) + " |")
    text = "\n".join(md) + "\n"
    (RESULTS / "judge_validation.md").write_text(text, encoding="utf-8")
    print(text)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("export")
    e.add_argument("--run", default=str(RESULTS / "runs" / "answers_hybrid_k5.jsonl"))
    e.add_argument("-n", type=int, default=30)
    e.add_argument("--seed", type=int, default=0)
    sub.add_parser("score")
    args = ap.parse_args()
    export(args.run, args.n, args.seed) if args.cmd == "export" else score()


if __name__ == "__main__":
    main()
