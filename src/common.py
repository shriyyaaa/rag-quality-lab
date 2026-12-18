"""Shared paths and loaders."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
INDEX = ROOT / "index"
RESULTS = ROOT / "results"

DEFAULT_EMBED_MODEL = "BAAI/bge-small-en-v1.5"


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, rows):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def load_chunks():
    return read_jsonl(DATA / "chunks.jsonl")


def load_questions():
    """Loads SQuAD questions plus any hand-written ones (questions_custom.jsonl) if present."""
    qs = read_jsonl(DATA / "eval" / "questions.jsonl")
    custom = DATA / "eval" / "questions_custom.jsonl"
    if custom.exists():
        qs += read_jsonl(custom)
    return qs
