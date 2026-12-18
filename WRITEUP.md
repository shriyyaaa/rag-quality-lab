# What failed and why

**Setup.** 30 Wikipedia articles (987 paragraph chunks), hybrid BM25 + dense retrieval (top 5), `llama3.2:3b` as generator and `qwen2.5:3b` as judge, all on a laptop CPU. 63 test questions: 45 from SQuAD v2 and 18 I wrote to break the system (multi-hop, paraphrase, confusable facts, arithmetic, unanswerable traps). Correctness was labelled by hand for every answer.

**Headline.** Retrieval found the right chunk for **94%** of answerable questions, and **84%** of answers were correct. But that average hides two very different results: **34/35 on SQuAD questions, 7/14 on my own**. Unanswerable questions were handled correctly only **5/14** times.

## 1. Retrieval was not the main problem

Of the 8 wrong answers, only **2 were caused by retrieval**. In 5 the correct chunk was in the context, and in a sixth the model stated both facts it needed correctly and then failed the arithmetic. The 2 retrieval misses were both caused by wording. *"Which large American city has no direct connection to the national freeway network?"* never reached the chunk saying Fresno is *"not directly linked to an Interstate highway"*, and a SQuAD question with no topic words (*"What were high court proceedings being held about?"*) retrieved EU law instead of a TV-channel dispute.

The benchmark's wording also decides which retriever looks best. On SQuAD, whose questions reuse the paragraph's wording, **BM25 beat dense retrieval** (Hit@5 0.94 vs 0.89). On my paraphrased questions BM25 fell to **0.60** while dense scored **1.00**. Hybrid retrieval was best overall (0.94) but *worse* than dense alone on paraphrases (0.80): when BM25 is confidently wrong, rank fusion pushes the right dense result down.

## 2. The model reads the right facts and still answers wrong

- **Arithmetic (3 of 3 wrong).** It found 1636 and 1890 and answered *"154 years"*. It found 1281 and 1347 and answered *"166 years"*. It subtracted a range incorrectly.
- **Picking the wrong one of two similar facts (3 cases).** *"Priestley"* instead of Scheele (both appear in the same chunk); *"St. Johns County"* (the river's name) instead of Duval County; *"San Bernardino"* (the top-ranked distractor) instead of Fresno.
- **Accepting false premises (6 of 9 unanswerable failures).** SQuAD's unanswerable questions change one detail ("**all** aviation communities" when the text says "the **first**"; a non-existent "University of Ann Arbor"). The model answers from the nearly matching sentence anyway. It abstained correctly 4/4 times when information was *clearly* missing, but only 1/10 times on these near-misses. A stricter prompt telling it to check the question's assumptions did not change this (1/10 again).

**Why:** a 3B model matches the question to the closest sentence instead of checking whether that sentence actually answers it, and it doesn't do arithmetic reliably.

## 3. The measurement failed too

Building the harness was as error-prone as the RAG system:

- **The prompt leaked into answers.** The citation example in the prompt (`[normans__015]`) was copied into **15 of 63** answers about unrelated topics.
- **Claims silently went missing.** The judge returned *no* claims for **34 of 55** answers, so the first faithfulness score (0.84) covered only 21 answers.
- **String matching gave a false pass.** "66" matched inside "166" until matching was changed to whole words.
- **The LLM judge was unreliable in both directions.** With the first prompt it marked 11 correct answers wrong. After I fixed that, it marked **7 of 8 wrong answers correct**, and those were exactly the hard cases. The claim checker marked *"154 years older"* as SUPPORTED, while its own explanation calculated 254. Plain whole-word string matching agreed with my labels on **48/49**.

**Why:** a 3B judge has the same weaknesses as the 3B generator (arithmetic, near-miss facts), so it fails on exactly the answers it most needs to catch. **Faithfulness also measures the wrong thing for false-premise questions:** an answer built from real sentences in the context scores as fully "faithful" even when it doesn't answer the question asked.

## What I would change next

1. Use a larger judge (7B+ or an API model), and report its agreement with human labels next to every score.
2. Add a "does this context actually answer the question?" check before generating, to target false premises.
3. Compute arithmetic in code (extract the numbers, then subtract) instead of asking the model.
4. Give dense retrieval more weight in fusion, and rewrite queries before retrieval to catch paraphrases.
5. Grow the custom set: 18 hand-written questions exposed more failures than 45 SQuAD questions did.
