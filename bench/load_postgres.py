"""Load FiQA into Postgres + pgvector: one table, a GIN index for keyword search, an HNSW index for vectors."""
import json
import time

import numpy as np
import psycopg
from pgvector.psycopg import register_vector

from common import DATA, DIMS, PG_DSN, RESULTS, load_corpus


def main():
    ids, texts = load_corpus()
    vecs = np.load(DATA / "doc_vecs.npy")
    out = {}
    with psycopg.connect(PG_DSN, autocommit=True) as conn:
        register_vector(conn)
        conn.execute("DROP TABLE IF EXISTS docs")
        conn.execute(f"""
            CREATE TABLE docs (
                id        text PRIMARY KEY,
                body      text NOT NULL,
                embedding vector({DIMS}) NOT NULL,
                tsv       tsvector GENERATED ALWAYS AS (to_tsvector('english', body)) STORED
            )""")

        t0 = time.time()
        with conn.cursor() as cur:
            with cur.copy("COPY docs (id, body, embedding) FROM STDIN WITH (FORMAT BINARY)") as copy:
                copy.set_types(["text", "text", "vector"])
                for did, txt, v in zip(ids, texts, vecs):
                    copy.write_row((did, txt, v))
        out["copy_s"] = time.time() - t0

        t0 = time.time()
        conn.execute("CREATE INDEX docs_tsv_gin ON docs USING gin (tsv)")
        out["gin_index_s"] = time.time() - t0

        t0 = time.time()
        conn.execute("CREATE INDEX docs_embedding_hnsw ON docs USING hnsw (embedding vector_cosine_ops) "
                     "WITH (m = 16, ef_construction = 64)")
        out["hnsw_index_s"] = time.time() - t0

        conn.execute("ANALYZE docs")
        row = conn.execute("""SELECT pg_table_size('docs'), pg_relation_size('docs_tsv_gin'),
                                     pg_relation_size('docs_embedding_hnsw'), pg_total_relation_size('docs'),
                                     (SELECT count(*) FROM docs)""").fetchone()
        out.update(table_bytes=row[0], gin_bytes=row[1], hnsw_bytes=row[2], total_bytes=row[3], rows=row[4])
        out["ready_s"] = out["copy_s"] + out["gin_index_s"] + out["hnsw_index_s"]

    print(json.dumps(out, indent=2))
    (RESULTS / "load_postgres.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
