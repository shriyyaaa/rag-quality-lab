"""
LLM-as-judge pieces:
  1. split an answer into atomic claims
  2. check each claim against the retrieved context  -> faithfulness
  3. check the answer against the reference answers   -> correctness
"""
import re

from src.llm import JUDGE_MODEL, chat_json

CLAIMS_PROMPT = """Split the answer below into short, self-contained factual claims.
Ignore citations like [doc__001]. Each claim must make sense on its own (replace pronouns with names).
If the answer is a refusal or says it doesn't know, return an empty list.

Question: {question}
Answer: {answer}

Return JSON: {{"claims": ["claim 1", "claim 2", ...]}}"""

VERIFY_PROMPT = """You are checking whether claims are supported by a context. Use ONLY the context,
not your own knowledge. A claim that is true in the real world but absent from the context is NOT_FOUND.

For each claim choose one verdict:
- SUPPORTED: the context states it or directly implies it.
- If the claim contains a calculation, redo it yourself from the numbers in the context.
  A wrong result is CONTRADICTED, even if the input numbers are correct.
- CONTRADICTED: the context says something incompatible.
- NOT_FOUND: the context does not contain this information.

Context:
{context}

Claims:
{claims}

Return JSON: {{"verdicts": [{{"claim": "...", "verdict": "SUPPORTED|CONTRADICTED|NOT_FOUND", "reason": "short"}}]}}"""

CORRECT_PROMPT = """Decide whether the model answer correctly answers the question, given the reference answer(s).

Step 1: write the model's final answer in a few words.
Step 2: compare it with the reference. Different wording is fine and extra details are fine.
Names must refer to the same person/place, and numbers must be equal (154 is NOT 254).
A refusal ("I don't know") with no answer is incorrect.

Question: {question}
Reference answer(s): {refs}
Model answer: {answer}

Return JSON: {{"final_answer": "...", "correct": true or false, "reason": "short"}}"""

VALID = {"SUPPORTED", "CONTRADICTED", "NOT_FOUND"}
JUDGE_ERROR = "JUDGE_ERROR"  # judge crashed / returned junk: excluded from faithfulness, counted separately


def sentence_claims(answer):
    """Fallback: one claim per sentence (citations removed)."""
    from src.rag import strip_citations
    text = strip_citations(answer)
    # don't split after initials or common abbreviations ("James O. McKinsey", "St. Johns")
    parts = re.split(r"(?<!\b[A-Z]\.)(?<!\bSt\.)(?<!\bDr\.)(?<!\bMr\.)(?<=[.!?])\s+", text)
    return [p.strip() for p in parts
            if len(p.split()) >= 3 and "know based on" not in p.lower()]


def extract_claims(question, answer, model=JUDGE_MODEL):
    """Returns (claims, used_fallback). In v1 the 3B judge returned an empty list for 34 of 55
    answered questions, which silently removed them from the faithfulness score."""
    out = chat_json(CLAIMS_PROMPT.format(question=question, answer=answer), model)
    claims = [c for c in out.get("claims", []) if isinstance(c, str) and c.strip()]
    if claims:
        return claims, False
    return sentence_claims(answer), True


def verify_claims(context, claims, model=JUDGE_MODEL):
    if not claims:
        return []
    numbered = "\n".join(f"{i + 1}. {c}" for i, c in enumerate(claims))
    out = chat_json(VERIFY_PROMPT.format(context=context, claims=numbered), model)
    if "_llm_failed" in out or "_parse_error" in out:
        return [{"claim": c, "verdict": JUDGE_ERROR, "reason": "judge call failed"} for c in claims]
    verdicts = out.get("verdicts", [])
    results = []
    for i, claim in enumerate(claims):  # align by position; fall back to NOT_FOUND if the judge skipped one
        v = verdicts[i] if i < len(verdicts) and isinstance(verdicts[i], dict) else {}
        verdict = str(v.get("verdict", "NOT_FOUND")).upper().strip()
        results.append({"claim": claim, "verdict": verdict if verdict in VALID else "NOT_FOUND",
                        "reason": v.get("reason", "")})
    return results


def judge_correct(question, refs, answer, model=JUDGE_MODEL):
    out = chat_json(CORRECT_PROMPT.format(question=question, refs=" | ".join(refs), answer=answer), model)
    if "_llm_failed" in out or "_parse_error" in out:
        return None  # unknown; excluded from the judge-correctness average
    val = out.get("correct", False)
    return val is True or str(val).lower() == "true"
