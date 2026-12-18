"""
Minimal Ollama client with an on-disk cache, so re-running the eval is instant and free.

Ollama must be running (the desktop app, or `ollama serve`) at http://localhost:11434.
Model names can be overridden with env vars:
  set RAG_GEN_MODEL=llama3.2:3b
  set RAG_JUDGE_MODEL=qwen2.5:7b
"""
import hashlib
import json
import os
import time
import urllib.error
import urllib.request

from src.common import ROOT

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")
GEN_MODEL = os.environ.get("RAG_GEN_MODEL", "llama3.2:3b")
JUDGE_MODEL = os.environ.get("RAG_JUDGE_MODEL", "qwen2.5:7b")

CACHE_PATH = ROOT / "cache" / "llm_cache.jsonl"
LLM_FAILED = "__LLM_FAILED__"  # returned (and cached) when the model loops on every retry
_cache = None


def _load_cache():
    global _cache
    if _cache is None:
        _cache = {}
        if CACHE_PATH.exists():
            with open(CACHE_PATH, encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        row = json.loads(line)
                        _cache[row["key"]] = row["value"]
    return _cache


def _save(key, value):
    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(CACHE_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps({"key": key, "value": value}, ensure_ascii=False) + "\n")


def chat(prompt: str, model: str, system: str | None = None, json_mode: bool = False,
         num_ctx: int = 8192, timeout: int = 600) -> str:
    """Single-turn chat. temperature=0 + fixed seed so results are reproducible."""
    messages = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
    payload = {"model": model, "messages": messages, "stream": False,
               "options": {"temperature": 0, "seed": 42, "num_ctx": num_ctx}}
    if json_mode:
        payload["format"] = "json"

    key = hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()
    cache = _load_cache()
    if key in cache:
        return cache[key]

    waits = [5, 20, 60]  # Ollama sometimes returns 500 when a model runner crashes or runs low on memory
    out = None
    for attempt in range(len(waits) + 1):
        req = urllib.request.Request(f"{OLLAMA_URL}/api/chat", data=json.dumps(payload).encode("utf-8"),
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                out = json.loads(resp.read().decode("utf-8"))["message"]["content"]
            break
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", "ignore")
            if "not found" in body:
                raise RuntimeError(f"Model '{model}' is not pulled. Run: ollama pull {model}") from e
            err = f"HTTP {e.code} from Ollama: {body.strip()[:300]}"
            if "repeat" in body:
                # The model got stuck in a loop. Same settings = same loop, so nudge them instead of waiting.
                payload = json.loads(json.dumps(payload))
                payload["options"].update(temperature=0.3 * (attempt + 1), seed=42 + attempt + 1,
                                          repeat_penalty=1.3, num_predict=600)
                print(f"\n[llm] {err}\n[llm] model got stuck repeating itself; retrying with "
                      f"temperature={payload['options']['temperature']:.1f}, repeat_penalty=1.3", flush=True)
                continue
        except (urllib.error.URLError, ConnectionError, TimeoutError) as e:
            err = f"Can't reach Ollama at {OLLAMA_URL} ({e}). Is the Ollama app running?"
        if attempt == len(waits):
            break
        print(f"\n[llm] {err}\n[llm] retrying in {waits[attempt]}s (attempt {attempt + 2}/{len(waits) + 1})...", flush=True)
        time.sleep(waits[attempt])

    if out is None:
        if "repeat" not in err:
            raise RuntimeError(err + "\nRe-run the same command: finished questions are cached.")
        # Give up on this one call, record it, and let the eval continue.
        print(f"[llm] giving up on this call after {len(waits) + 1} attempts; recording it as a failure.", flush=True)
        out = LLM_FAILED

    cache[key] = out
    _save(key, out)
    return out


def chat_json(prompt: str, model: str, system: str | None = None) -> dict:
    raw = chat(prompt, model, system=system, json_mode=True)
    if raw == LLM_FAILED:
        return {"_llm_failed": True}
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return {"_parse_error": raw}
