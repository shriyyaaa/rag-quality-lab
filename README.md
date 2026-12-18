# RAG Answer Quality Lab

A small retrieval-augmented Q&A system over 30 Wikipedia articles, plus an evaluation harness that measures **retrieval hit-rate**, **answer faithfulness**, correctness, abstention and citation validity. Everything runs locally on a laptop CPU with open models via [Ollama](https://ollama.com).

**Write-up of what failed and why → [WRITEUP.md](WRITEUP.md)**

## What's in it

| Part | Details |
|---|---|
| Corpus | 30 Wikipedia articles from the SQuAD v2.0 dev set, split into 987 paragraph chunks |
| Retrieval | BM25 (`rank_bm25`), dense (`BAAI/bge-small-en-v1.5`), and hybrid (reciprocal rank fusion) |
| Generation | `llama3.2:3b` via Ollama, answers only from retrieved chunks, cites chunk ids, says "I don't know" otherwise |
| Judge | `qwen2.5:3b` via Ollama (a different model from the generator): splits answers into claims and checks each against the retrieved context |
| Eval set | 63 questions: 45 sampled from SQuAD v2 (35 answerable, 10 unanswerable) + 18 hand-written adversarial questions (multi-hop, paraphrase, confusable facts, numeric, unanswerable traps) |

## Repo layout

```
data/
  raw/                       30 articles as text (generated)
  chunks.jsonl               987 chunks with ids like normans__015
  eval/questions.jsonl       45 SQuAD questions with gold chunk ids
  eval/questions_custom.jsonl 18 hand-written adversarial questions (each has a "note" explaining the trap)
  sources.csv                attribution + license per article
scripts/prepare_data.py      SQuAD v2 parquet -> corpus + eval set
src/
  retrieve.py                BM25 / dense / hybrid retrievers
  ingest.py                  builds the embedding index
  llm.py                     Ollama client with on-disk cache and retries
  rag.py                     retrieve -> prompt -> answer with citations
eval/
  eval_retrieval.py          Hit@k and MRR (chunk and document level)
  eval_answers.py            faithfulness, correctness, abstention, citations
  judge.py                   LLM-as-judge prompts
  judge_check.py             export claims for hand-labelling, score judge agreement
  compare_human.py           compare judge / string match with human correctness labels
results/                     tables (.md), per-question outputs (runs/), human labels (.csv)
```

## Run it

Tested on Windows 11 with Python 3.11, CPU only (no GPU).

```bash
# 1. Environment
python -m venv .venv
.venv\Scripts\activate            # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

# 2. Data (only needed to rebuild data/ from scratch; the generated files are already in the repo)
pip install -U huggingface_hub
hf download rajpurkar/squad_v2 --repo-type dataset --local-dir data/squad_v2
python scripts/prepare_data.py --parquet data/squad_v2/squad_v2/validation-00000-of-00001.parquet

# 3. Embedding index (~2 min on CPU)
python -m src.ingest

# 4. Retrieval evaluation (no LLM needed)
python -m eval.eval_retrieval

# 5. Models for generation and judging
ollama pull llama3.2:3b
ollama pull qwen2.5:3b
set RAG_JUDGE_MODEL=qwen2.5:3b    # macOS/Linux: export RAG_JUDGE_MODEL=qwen2.5:3b

# 6. Ask one question
python -m src.rag "Who did Edward make archbishop of Canterbury?"

# 7. Answer evaluation (~30-45 min for 63 questions on a laptop CPU; all LLM calls are cached)
python -m eval.eval_answers --configs hybrid:5
python -m eval.eval_answers --configs hybrid:5 --prompt strict   # optional: stricter prompt

# 8. Compare automatic metrics with the human labels
python -m eval.compare_human --review results/manual_review_hybrid_k5_v2.csv --run results/runs/answers_hybrid_k5.jsonl
```

Use `--limit 5` on `eval_answers` for a quick smoke test. If a run stops, re-run the same command: finished questions come from the cache.

## Results

### Retrieval (49 answerable questions)

| Method | Chunk Hit@1 | Chunk Hit@5 | Chunk MRR | Doc Hit@1 |
|---|---|---|---|---|
| BM25 | 0.653 | 0.898 | 0.756 | 0.939 |
| Dense (bge-small) | 0.694 | 0.918 | 0.774 | 0.857 |
| **Hybrid (RRF)** | 0.673 | **0.939** | **0.777** | 0.878 |

Chunk-level Hit@5 by question type:

| Type | n | BM25 | Dense | Hybrid |
|---|---|---|---|---|
| SQuAD answerable | 35 | 0.943 | 0.886 | **0.971** |
| Paraphrase (custom) | 5 | 0.600 | **1.000** | 0.800 |
| Multi-hop (custom) | 4 | 0.750 | **1.000** | 0.750 |
| Confusion (custom) | 4 | 1.000 | 1.000 | 1.000 |

### Answer quality (hybrid retrieval, k=5, base prompt; correctness labelled by hand)

| Question type | n | Retrieval hit | Correct / handled correctly |
|---|---|---|---|
| SQuAD answerable | 35 | 0.97 | **34 / 35** |
| Custom: confusion | 4 | 1.00 | 3 / 4 |
| Custom: paraphrase | 5 | 0.80 | 3 / 5 |
| Custom: multi-hop | 4 | 0.75 | **1 / 4** |
| Custom: numeric | 1 | 1.00 | 0 / 1 |
| **All answerable** | **49** | **0.94** | **41 / 49 (84%)** |
| Unanswerable (should say "I don't know") | 14 | – | **5 / 14** |

### Can the automatic metrics be trusted? (49 answerable questions vs human labels)

| Metric | Agrees with human | Marked wrong answers correct | Marked correct answers wrong |
|---|---|---|---|
| LLM judge, prompt v1 | 34 / 49 | 4 | 11 |
| LLM judge, prompt v2 | 41 / 49 | **7** | 1 |
| String match (whole-word) | **48 / 49** | 0 | 1 |

Full automatic tables (faithfulness, hallucination rate, citation validity, abstention) are in `results/answer_results_base.md` and `results/retrieval_results.md`; per-question outputs and claim verdicts are in `results/runs/`.

## Limitations

- Small eval set: groups of 1–5 questions are examples, not rates.
- A 3B judge (chosen to fit in laptop RAM) is unreliable for correctness, see the table above. Faithfulness scores come from the same judge and should be read with that in mind.
- One corpus, one generator, one judge; SQuAD's own "unanswerable" labels include at least one questionable case.

## Data and license

Articles and questions come from [SQuAD v2.0](https://rajpurkar.github.io/SQuAD-explorer/) (Rajpurkar et al., 2018), derived from Wikipedia, licensed **CC BY-SA 4.0**. Per-article attribution is in `data/sources.csv`. The 18 custom questions in `data/eval/questions_custom.jsonl` are original to this project.
