"""Embed the FiQA corpus + test queries once, locally, so both databases get identical vectors.

Laptop-safe on purpose: one process, a few threads, small batches, progress saved in chunks
(so a restart resumes instead of starting over), and it stops itself if free memory gets low.
An earlier version used parallel=0 (one model copy per CPU core) and took down a 48 GB Mac.
"""
import os
import re
import resource
import subprocess
import time

import numpy as np
from fastembed import TextEmbedding

from common import DATA, EMBED_MODEL, QUERY_PREFIX, load_corpus, load_test_queries

THREADS = int(os.getenv("EMBED_THREADS", "4"))
CHUNK = 2000
MIN_FREE_GB = 6.0
CHUNKS = DATA / "chunks"


def available_gb():
    """free + inactive + speculative pages from vm_stat (what macOS can hand out without swapping hard)."""
    out = subprocess.run(["vm_stat"], capture_output=True, text=True).stdout
    page = int(re.search(r"page size of (\d+)", out).group(1))
    pages = sum(int(re.search(rf"{k}:\s+(\d+)", out).group(1))
                for k in ("Pages free", "Pages inactive", "Pages speculative"))
    return pages * page / 1e9


def rss_gb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9  # bytes on macOS


def main():
    try:
        os.nice(10)  # stay out of the way of everything else running
    except OSError:
        pass
    CHUNKS.mkdir(exist_ok=True)
    ids, texts = load_corpus()
    qids, qtexts, _ = load_test_queries()
    model = TextEmbedding(EMBED_MODEL, threads=THREADS)

    if not (DATA / "query_vecs.npy").exists():
        q = np.array(list(model.embed([QUERY_PREFIX + t for t in qtexts], batch_size=32)), dtype=np.float32)
        np.save(DATA / "query_vecs.npy", q)

    t0 = time.time()
    for start in range(0, len(texts), CHUNK):
        path = CHUNKS / f"{start:06d}.npy"
        if path.exists():
            continue
        free = available_gb()
        if free < MIN_FREE_GB:
            raise SystemExit(f"stopping: only {free:.1f} GB available (< {MIN_FREE_GB}). Rerun later to resume.")
        vecs = np.array(list(model.embed(texts[start:start + CHUNK], batch_size=32)), dtype=np.float32)
        np.save(path, vecs)
        print(f"{start + len(vecs):>6}/{len(texts)} docs  {time.time() - t0:6.0f}s  "
              f"rss {rss_gb():.2f} GB  available {free:.1f} GB", flush=True)

    parts = [np.load(CHUNKS / f"{s:06d}.npy") for s in range(0, len(texts), CHUNK)]
    d = np.concatenate(parts)
    assert d.shape == (len(texts), 384), d.shape
    np.save(DATA / "doc_vecs.npy", d)
    print(f"done: {d.shape} in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
