## Answer quality (generator: `llama3.2:3b`, judge: `qwen2.5:3b`)

| Config | n | Retrieval hit | Correct (judge) | Correct (match) | Faithfulness | Halluc. rate | Abstain (unans.) | False abstain | Citations valid | Faithful-but-wrong |
|---|---|---|---|---|---|---|---|---|---|---|
| hybrid, k=5 | 63 | 0.94 | 0.67 | 0.82 | 0.84 | 0.11 | 0.36 | 0.06 | 0.71 | 4 |

- **Correct**: answerable questions only. *Faithfulness*: share of claims supported by the retrieved context (answered questions only). *Halluc. rate*: answered questions with ≥1 unsupported claim.
- **Abstain (unans.)**: higher is better. *False abstain*: said "I don't know" on an answerable question.
- **Faithful-but-wrong**: fully grounded in the context, but the context was the wrong one.

### By question type: hybrid_k5

| Type | n | Retrieval hit | Correct (judge) | Faithfulness | Abstain (unans.) | False abstain |
|---|---|---|---|---|---|---|
| confusion | 4 | 1.00 | 1.00 | 0.75 | – | 0.00 |
| multi_hop | 4 | 0.75 | 0.75 | 0.67 | – | 0.00 |
| numeric | 1 | 1.00 | 0.00 | 0.50 | – | 0.00 |
| paraphrase | 5 | 0.80 | 0.60 | 0.50 | – | 0.20 |
| squad_answerable | 35 | 0.97 | 0.66 | 0.98 | – | 0.06 |
| squad_unanswerable | 10 | – | – | 1.00 | 0.20 | – |
| unanswerable_custom | 4 | – | – | 0.50 | 0.75 | – |
