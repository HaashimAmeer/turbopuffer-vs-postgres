"""Load the same docs + the same vectors into a turbopuffer namespace."""
import base64
import json
import os
import time

import numpy as np
import turbopuffer

from common import DATA, DIMS, RESULTS, TPUF_NAMESPACE, load_corpus, load_env

SCHEMA = {
    # same text processing as Postgres' 'english' config: lowercase, stem, drop stopwords
    "text": {"type": "string",
             "full_text_search": {"language": "english", "stemming": True,
                                  "remove_stopwords": True, "case_sensitive": False}},
    "vector": {"type": f"[{DIMS}]f32", "ann": True},
}
BATCH = 5000  # ~12 MB per request, past the 3.2 MB point where the 50% batch discount kicks in


def b64(v):
    return base64.b64encode(np.asarray(v, dtype="<f4").tobytes()).decode()


def client():
    load_env()
    return turbopuffer.Turbopuffer(api_key=os.environ["TURBOPUFFER_API_KEY"],
                                   region=os.environ.get("TURBOPUFFER_REGION", "gcp-us-west1"))


def main():
    ids, texts = load_corpus()
    vecs = np.load(DATA / "doc_vecs.npy")
    ns = client().namespace(TPUF_NAMESPACE)
    out = {"batches": []}

    t0 = time.time()
    for s in range(0, len(ids), BATCH):
        tb = time.time()
        res = ns.write(
            upsert_columns={"id": ids[s:s + BATCH],
                            "vector": [b64(v) for v in vecs[s:s + BATCH]],
                            "text": texts[s:s + BATCH]},
            distance_metric="cosine_distance",
            schema=SCHEMA,
        )
        billing = getattr(res, "billing", None)
        out["batches"].append({"rows": res.rows_affected, "s": round(time.time() - tb, 2),
                               "billable_bytes": getattr(billing, "billable_logical_bytes_written", None)})
        print(out["batches"][-1], flush=True)
    out["write_s"] = time.time() - t0

    # Data is queryable right away (unindexed rows get brute-forced), but wait for the index to catch up
    t1 = time.time()
    while True:
        md = ns.metadata()
        status = getattr(md.index, "status", None) if getattr(md, "index", None) else None
        if status == "up-to-date":
            break
        if time.time() - t1 > 900:
            print("index still updating after 15 min, moving on")
            break
        time.sleep(3)
    out["index_wait_s"] = time.time() - t1
    out["ready_s"] = out["write_s"] + out["index_wait_s"]
    md = ns.metadata()
    out["approx_row_count"] = getattr(md, "approx_row_count", None)
    out["approx_logical_bytes"] = getattr(md, "approx_logical_bytes", None)
    print(json.dumps(out, indent=2, default=str))
    (RESULTS / "load_tpuf.json").write_text(json.dumps(out, indent=2, default=str))


if __name__ == "__main__":
    main()
