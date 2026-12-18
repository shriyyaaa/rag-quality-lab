"""
Compare automatic correctness (LLM judge, string match) against human labels.

The review CSV needs at least: id, answer, human_correct (1 / 0 / blank = skip), failure_category.
Labels belong to one specific run: if an answer in the run differs from the one in the CSV
(e.g. after changing the prompt), that row is skipped and reported.

Usage:
  python -m eval.compare_human --review results/manual_review_hybrid_k5.csv --run results/runs/answers_hybrid_k5_v1.jsonl
"""
import argparse
import csv
from pathlib import Path
from collections import Counter

from src.common import RESULTS, read_jsonl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--review", default=str(RESULTS / "manual_review_hybrid_k5.csv"))
    ap.add_argument("--run", default=str(RESULTS / "runs" / "answers_hybrid_k5_v1.jsonl"))
    args = ap.parse_args()

    with open(args.review, encoding="utf-8-sig") as f:
        labels = {r["id"]: r for r in csv.DictReader(f)}
    run = {r["id"]: r for r in read_jsonl(args.run)}

    rows, changed = [], []
    for qid, lab in labels.items():
        r = run.get(qid)
        if r is None or lab["human_correct"].strip() == "":
            continue
        if " ".join(r["answer"].split()) != " ".join(lab["answer"].split()):
            changed.append(qid)
            continue
        rows.append((r, lab["human_correct"].strip() == "1", lab["failure_category"]))

    ans = [(r, h) for r, h, _ in rows if r["answerable"]]
    lines = [f"## Automatic metrics vs human labels ({len(ans)} answerable questions)", "",
             "| Metric | Accuracy (human) | Agrees with human | False positives | False negatives |", "|---|---|---|---|---|"]
    lines.append(f"| Human label | {sum(h for _, h in ans) / len(ans):.2f} | – | – | – |")
    for key, label in (("correct_judge", "LLM judge"), ("correct_match", "String match")):
        auto = [(bool(r.get(key)), h) for r, h in ans]
        agree = sum(a == h for a, h in auto)
        fp = sum(a and not h for a, h in auto)
        fn = sum(h and not a for a, h in auto)
        lines.append(f"| {label} | {sum(a for a, _ in auto) / len(auto):.2f} | {agree}/{len(auto)} | {fp} | {fn} |")

    cats = Counter(c for _, _, c in rows)
    lines += ["", "### Failure categories (human)", "", "| Category | Count |", "|---|---|"]
    lines += [f"| {c} | {n} |" for c, n in cats.most_common()]
    if changed:
        lines += ["", f"_Skipped {len(changed)} questions whose answer differs from the labelled one: {', '.join(changed)}_"]

    md = "\n".join(lines) + "\n"
    out = RESULTS / ("human_vs_auto_" + Path(args.run).stem.replace("answers_", "") + ".md")
    out.write_text(md, encoding="utf-8")
    print(f"Saved {out}")
    print(md)


if __name__ == "__main__":
    main()
