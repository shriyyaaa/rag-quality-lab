## Retrieval results (49 answerable questions, embed model: `BAAI/bge-small-en-v1.5`)

| Method | Level | Hit@1 | Hit@3 | Hit@5 | Hit@10 | MRR |
|---|---|---|---|---|---|---|
| bm25 | chunk | 0.653 | 0.816 | 0.898 | 0.918 | 0.756 |
| bm25 | doc | 0.939 | 0.980 | 0.980 | 0.980 | 0.956 |
| dense | chunk | 0.694 | 0.816 | 0.918 | 0.939 | 0.774 |
| dense | doc | 0.857 | 0.959 | 0.959 | 0.959 | 0.901 |
| hybrid | chunk | 0.673 | 0.857 | 0.939 | 0.959 | 0.777 |
| hybrid | doc | 0.878 | 0.959 | 0.980 | 0.980 | 0.917 |

### Chunk-level Hit@5 by question type

| Type | n | bm25 | dense | hybrid |
|---|---|---|---|---|
| confusion | 4 | 1.000 | 1.000 | 1.000 |
| multi_hop | 4 | 0.750 | 1.000 | 0.750 |
| numeric | 1 | 1.000 | 1.000 | 1.000 |
| paraphrase | 5 | 0.600 | 1.000 | 0.800 |
| squad_answerable | 35 | 0.943 | 0.886 | 0.971 |
