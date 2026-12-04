"""Shared helpers: dataset loading, metrics, config."""
import json
import math
import os
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
FIQA = DATA / "fiqa"
RESULTS = ROOT / "results"

EMBED_MODEL = "BAAI/bge-small-en-v1.5"   # 384 dims, runs locally, no API needed
DIMS = 384
# bge's recommended prefix for retrieval queries (docs get no prefix)
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

PG_DSN = os.getenv("PG_DSN", "host=localhost port=5432 dbname=tpuf_bench")
TPUF_NAMESPACE = os.getenv("TPUF_NAMESPACE", "fiqa-bge-small")


def load_env():
    """Read .env into os.environ (keeps the API key out of the code)."""
    env = ROOT / ".env"
    if env.exists():
        for line in env.read_text().splitlines():
            if "=" in line and not line.startswith("#"):
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip())


def load_corpus():
    ids, texts = [], []
    with open(FIQA / "corpus.jsonl") as f:
        for line in f:
            d = json.loads(line)
            ids.append(d["_id"])
            # FiQA titles are empty, but keep this general
            texts.append((d.get("title", "") + " " + d["text"]).strip())
    return ids, texts


def load_test_queries():
    """The 648 FiQA test questions + which answers a human marked relevant."""
    qrels = {}
    with open(FIQA / "qrels" / "test.tsv") as f:
        next(f)  # header
        for line in f:
            qid, did, score = line.rstrip("\n").split("\t")
            if int(score) > 0:
                qrels.setdefault(qid, {})[did] = int(score)
    queries = {}
    with open(FIQA / "queries.jsonl") as f:
        for line in f:
            d = json.loads(line)
            if d["_id"] in qrels:
                queries[d["_id"]] = d["text"]
    qids = sorted(queries, key=lambda x: int(x))
    return qids, [queries[q] for q in qids], qrels


def ndcg_at_k(ranked_ids, relevant, k=10):
    dcg = 0.0
    for i, did in enumerate(ranked_ids[:k]):
        rel = relevant.get(did, 0)
        if rel:
            dcg += (2 ** rel - 1) / math.log2(i + 2)
    ideal = sorted(relevant.values(), reverse=True)[:k]
    idcg = sum((2 ** r - 1) / math.log2(i + 2) for i, r in enumerate(ideal))
    return dcg / idcg if idcg else 0.0


def recall_at_k(ranked_ids, relevant, k=10):
    if not relevant:
        return 0.0
    return len(set(ranked_ids[:k]) & set(relevant)) / len(relevant)


def pct(values, p):
    return float(np.percentile(np.asarray(values, dtype=float), p))


def rrf(lists, k=60, limit=10):
    """Reciprocal rank fusion, same formula turbopuffer uses server-side."""
    scores = {}
    for lst in lists:
        for rank, did in enumerate(lst, start=1):
            scores[did] = scores.get(did, 0.0) + 1.0 / (k + rank)
    return [d for d, _ in sorted(scores.items(), key=lambda x: -x[1])][:limit]
