## Automatic metrics vs human labels (49 answerable questions)

| Metric | Accuracy (human) | Agrees with human | False positives | False negatives |
|---|---|---|---|---|
| Human label | 0.82 | – | – | – |
| LLM judge | 0.67 | 34/49 | 4 | 11 |
| String match | 0.82 | 47/49 | 1 | 1 |

### Failure categories (human)

| Category | Count |
|---|---|
| ok | 40 |
| abstained_ok | 5 |
| false_premise_accepted | 5 |
| fabricated | 3 |
| reasoning_error | 3 |
| retrieval_miss | 2 |
| wrong_entity | 2 |
| off_target | 1 |
| over_cautious | 1 |
