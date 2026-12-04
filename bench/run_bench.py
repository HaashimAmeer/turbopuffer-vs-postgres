"""Run the same 648 FiQA test questions through Postgres and turbopuffer.

Modes: keyword, vector, hybrid (RRF of both). Every query runs twice; latency comes from
the 2nd pass (warm), relevance from the results. Sequential, one query at a time.
"""
import json
import os
import sys
import time

import numpy as np
import psycopg
from pgvector.psycopg import register_vector

from common import (DATA, PG_DSN, RESULTS, TPUF_NAMESPACE, load_corpus, load_test_queries,
                    ndcg_at_k, pct, recall_at_k)
from load_tpuf import client

K = 10
FUSE_DEPTH = 50  # candidates per side going into RRF

# plainto_tsquery stems + drops stopwords, then swap AND for OR ('simple' keeps the stems as-is)
OR_Q = "to_tsquery('simple', replace(plainto_tsquery('english', %(q)s)::text, ' & ', ' | '))"
PG_SQL = {
    # what most people write first: websearch_to_tsquery ANDs every word
    "pg_keyword_and": f"""SELECT id FROM docs, websearch_to_tsquery('english', %(q)s) q
                          WHERE tsv @@ q ORDER BY ts_rank(tsv, q) DESC LIMIT {K}""",
    # the fix: OR the words together so a natural question still matches
    "pg_keyword": f"""SELECT id FROM docs, {OR_Q} q
                      WHERE tsv @@ q ORDER BY ts_rank(tsv, q) DESC LIMIT {K}""",
    "pg_vector": f"SELECT id FROM docs ORDER BY embedding <=> %(v)s LIMIT {K}",
    "pg_hybrid": f"""
        WITH v AS (SELECT id, row_number() OVER () AS r FROM
                     (SELECT id FROM docs ORDER BY embedding <=> %(v)s LIMIT {FUSE_DEPTH}) s),
             k AS (SELECT id, row_number() OVER () AS r FROM
                     (SELECT id FROM docs, {OR_Q} q WHERE tsv @@ q
                      ORDER BY ts_rank(tsv, q) DESC LIMIT {FUSE_DEPTH}) s)
        SELECT coalesce(v.id, k.id) AS id,
               coalesce(1.0 / (60 + v.r), 0) + coalesce(1.0 / (60 + k.r), 0) AS score
        FROM v FULL OUTER JOIN k ON v.id = k.id
        ORDER BY score DESC LIMIT {K}""",
}


def run_pg(qtexts, qvecs):
    out = {m: {"ids": [], "ms": [], "first_pass_ms": []} for m in PG_SQL}
    with psycopg.connect(PG_DSN, autocommit=True) as conn:
        register_vector(conn)
        conn.execute("SET hnsw.ef_search = 100")  # default is 40; needs to be >= the 50 we pull for hybrid
        for mode, sql in PG_SQL.items():
            for p in (0, 1):
                for qt, qv in zip(qtexts, qvecs):
                    t = time.perf_counter()
                    rows = conn.execute(sql, {"q": qt, "v": qv}).fetchall()
                    ms = (time.perf_counter() - t) * 1000
                    if p == 0:
                        out[mode]["first_pass_ms"].append(ms)
                    else:
                        out[mode]["ms"].append(ms)
                        out[mode]["ids"].append([r[0] for r in rows])
            print(mode, "done", flush=True)
        # pgvector default ef_search, recall only
        conn.execute("SET hnsw.ef_search = 40")
        out["pg_vector_ef40"] = {"ids": [[r[0] for r in conn.execute(PG_SQL["pg_vector"], {"v": qv}).fetchall()]
                                         for qv in qvecs]}
        sample_q = qtexts[0]
        explains = {}
        conn.execute("SET hnsw.ef_search = 100")
        for mode in ("pg_keyword_and", "pg_keyword", "pg_vector"):
            plan = conn.execute("EXPLAIN (ANALYZE, BUFFERS) " + PG_SQL[mode], {"q": sample_q, "v": qvecs[0]}).fetchall()
            explains[mode] = "\n".join(r[0] for r in plan)
        out["_explain"] = {"query": sample_q, "plans": explains}
    return out


def run_tpuf(qtexts, qvecs):
    ns = client().namespace(TPUF_NAMESPACE)
    modes = {
        "tp_keyword": lambda qt, qv: ns.query(rank_by=("text", "BM25", qt), limit=K),
        "tp_vector": lambda qt, qv: ns.query(rank_by=("vector", "ANN", qv.tolist()), limit=K),
        "tp_hybrid": lambda qt, qv: ns.multi_query(
            queries=[{"rank_by": ("vector", "ANN", qv.tolist()), "limit": FUSE_DEPTH},
                     {"rank_by": ("text", "BM25", qt), "limit": FUSE_DEPTH}],
            rerank_by=("RRF",)),
    }
    out = {}
    billed = 0
    for mode, fn in modes.items():
        o = out[mode] = {"ids": [], "ms": [], "first_pass_ms": [], "server_ms": [], "exec_ms": [], "temps": [],
                         "first_temps": []}
        for p in (0, 1):
            for qt, qv in zip(qtexts, qvecs):
                t = time.perf_counter()
                res = fn(qt, qv)
                ms = (time.perf_counter() - t) * 1000
                rows = res.results[0].rows if hasattr(res, "results") and mode == "tp_hybrid" else res.rows
                perf = getattr(res, "performance", None)
                bill = getattr(res, "billing", None)
                billed += getattr(bill, "billable_logical_bytes_queried", 0) or 0
                temp = getattr(perf, "cache_temperature", None)
                if p == 0:
                    o["first_pass_ms"].append(ms)
                    o["first_temps"].append(temp)
                else:
                    o["ms"].append(ms)
                    o["ids"].append([str(r.id) for r in rows][:K])
                    o["server_ms"].append(getattr(perf, "server_total_ms", None))
                    o["exec_ms"].append(getattr(perf, "query_execution_ms", None))
                    o["temps"].append(temp)
        print(mode, "done", flush=True)
    out["_billable_bytes_queried"] = billed
    return out


def exact_top_k(qvecs):
    ids, _ = load_corpus()
    d = np.load(DATA / "doc_vecs.npy")
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    q = qvecs / np.linalg.norm(qvecs, axis=1, keepdims=True)
    top = np.argsort(-(q @ d.T), axis=1)[:, :K]
    return [[ids[i] for i in row] for row in top]


def lat(v):
    v = [x for x in v if x is not None]
    return {"p50": round(pct(v, 50), 1), "p90": round(pct(v, 90), 1), "p99": round(pct(v, 99), 1)} if v else None


def main():
    qids, qtexts, qrels = load_test_queries()
    qvecs = np.load(DATA / "query_vecs.npy")
    which = sys.argv[1:] or ["pg", "tp"]
    raw = {}
    if "pg" in which:
        raw.update(run_pg(qtexts, qvecs))
    if "tp" in which:
        raw.update(run_tpuf(qtexts, qvecs))
    exact = exact_top_k(qvecs)

    summary = {}
    for mode, o in raw.items():
        if mode.startswith("_"):
            continue
        rels = [qrels[q] for q in qids]
        s = {"ndcg@10": round(float(np.mean([ndcg_at_k(r, rel) for r, rel in zip(o["ids"], rels)])), 4),
             "recall@10": round(float(np.mean([recall_at_k(r, rel) for r, rel in zip(o["ids"], rels)])), 4),
             "zero_result_pct": round(100 * float(np.mean([len(r) == 0 for r in o["ids"]])), 1)}
        if "vector" in mode:
            s["ann_recall_vs_exact"] = round(float(np.mean([len(set(r) & set(e)) / K for r, e in zip(o["ids"], exact)])), 4)
        if "ms" in o:
            s["latency_ms"] = lat(o["ms"])
            s["first_pass_latency_ms"] = lat(o["first_pass_ms"])
            s["very_first_query_ms"] = round(o["first_pass_ms"][0], 1)
        if "server_ms" in o:
            s["server_ms"] = lat(o["server_ms"])
            s["exec_ms"] = lat(o["exec_ms"])
            s["cache_temps_2nd_pass"] = {t: o["temps"].count(t) for t in set(o["temps"])}
            s["cache_temps_1st_pass"] = {str(t): o["first_temps"].count(t) for t in set(o["first_temps"])}
            s["first_query_temp"] = o["first_temps"][0]
        summary[mode] = s
    if "_billable_bytes_queried" in raw:
        summary["_tp_billable_bytes_queried"] = raw["_billable_bytes_queried"]
    if "_explain" in raw:
        (RESULTS / "explain.txt").write_text(f"query: {raw['_explain']['query']}\n\n" + "\n\n".join(
            f"== {m} ==\n{p}" for m, p in raw["_explain"]["plans"].items()))
    prev = RESULTS / "summary.json"
    merged = json.loads(prev.read_text()) if prev.exists() else {}
    merged.update(summary)
    prev.write_text(json.dumps(merged, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
