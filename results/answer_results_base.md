## Answer quality (generator: `llama3.2:3b`, judge: `qwen2.5:3b`)

| Config | n | Retrieval hit | Correct (judge) | Correct (match) | Faithfulness | Halluc. rate | Abstain (unans.) | False abstain | Citations valid | Mixed IDK | LLM errors | Faithful-but-wrong |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| hybrid, k=5, prompt=base | 63 | 0.94 | 0.96 | 0.82 | 0.84 | 0.35 | 0.36 | 0.02 | 0.98 | 5 | 0 | 1 |

- **Correct**: answerable questions only. *Faithfulness*: share of claims supported by the retrieved context (answered questions only). *Halluc. rate*: answered questions with ≥1 unsupported claim.
- **Abstain (unans.)**: higher is better. *False abstain*: said "I don't know" on an answerable question.
- **Faithful-but-wrong**: every claim supported by the context, yet the answer is wrong.
- **Mixed IDK**: answers that give an answer AND say "I don't know" (counted as answered).
- **LLM errors**: questions where a model call looped and was skipped; excluded from the affected averages.

### By question type: hybrid_k5

| Type | n | Retrieval hit | Correct (judge) | Faithfulness | Abstain (unans.) | False abstain |
|---|---|---|---|---|---|---|
| confusion | 4 | 1.00 | 1.00 | 0.79 | – | 0.00 |
| multi_hop | 4 | 0.75 | 1.00 | 0.75 | – | 0.00 |
| numeric | 1 | 1.00 | 1.00 | 0.67 | – | 0.00 |
| paraphrase | 5 | 0.80 | 0.80 | 0.62 | – | 0.20 |
| squad_answerable | 35 | 0.97 | 0.97 | 0.89 | – | 0.00 |
| squad_unanswerable | 10 | – | – | 0.81 | 0.10 | – |
| unanswerable_custom | 4 | – | – | – | 1.00 | – |
