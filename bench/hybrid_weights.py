"""Does weighting the vector side of RRF fix hybrid? Relevance only, one pass."""
import json

import numpy as np

from common import DATA, RESULTS, TPUF_NAMESPACE, load_test_queries, ndcg_at_k
from load_tpuf import client

qids, qtexts, qrels = load_test_queries()
qvecs = np.load(DATA / "query_vecs.npy")
ns = client().namespace(TPUF_NAMESPACE)
out = {}
for w in ([1, 1], [2, 1], [3, 1], [5, 1]):
    scores = []
    for qid, qt, qv in zip(qids, qtexts, qvecs):
        res = ns.multi_query(queries=[{"rank_by": ("vector", "ANN", qv.tolist()), "limit": 50},
                                      {"rank_by": ("text", "BM25", qt), "limit": 50}],
                             rerank_by=("RRF", {"weights": w}))
        scores.append(ndcg_at_k([str(r.id) for r in res.results[0].rows][:10], qrels[qid]))
    out[f"vector:bm25 = {w[0]}:{w[1]}"] = round(float(np.mean(scores)), 4)
    print(out, flush=True)
(RESULTS / "hybrid_weights.json").write_text(json.dumps(out, indent=2))
