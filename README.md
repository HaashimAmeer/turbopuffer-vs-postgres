# turbopuffer vs Postgres on 648 real search questions

This year I spent a lot of time making search fast in Postgres - 84.6M rows of voter data at a civic-tech nonprofit, filters from 60s down to 1.2s. I wanted to see what the same kind of search looks like on turbopuffer, so I ran both side by side on a public dataset. Same docs, same vectors, same questions.

It's the POC I'd want to build if a team on Postgres + pgvector asked whether they should move their search to turbopuffer.

## Bottom line

If a team on Postgres + pgvector asked me whether to switch, here's what I'd tell them.

Stay on Postgres if your search is mostly vector search over data that fits in memory. At 57K docs pgvector matched turbopuffer on quality and was faster, and you already run it.

Move to turbopuffer when either of these is true:

- Keyword or hybrid search matters. Postgres' built-in ranking scored 0.147 vs turbopuffer's BM25 at 0.253 on the same text, and the default Postgres query returned nothing for 60% of real questions. You can patch that with extensions, but that's more to run.
- Your vectors are outgrowing RAM. pgvector's index took about 2 KB per doc here, so roughly 20 GB of memory per 10M docs. turbopuffer keeps data on object storage at $0.33/GB-month.

Either way, test on your own queries first. Hybrid search sounded like a free win and made results worse here until I weighted it.

![nDCG@10 by search type](results/quality.png)

## Setup

- Data: FiQA from the BEIR benchmark - 57,638 answers from finance forums & 648 test questions, each with the answers a person marked as relevant. That last part is what lets me score quality instead of eyeballing it.
- Vectors: bge-small-en-v1.5 (384 dims), embedded once on my laptop. Both databases got the exact same vectors, so any quality difference comes from the database and not the model.
- Postgres: 16 + pgvector 0.8.7 on my MacBook. One table, a GIN index for keyword search, an HNSW index for vectors.
- turbopuffer: Launch plan, gcp-us-west1 (closest region to Seattle). Same text settings as Postgres' `english` config - lowercase, stemming, stopwords removed.

Every question runs as keyword, vector, and hybrid (both fused with RRF, k=60). Everything runs twice, one query at a time, and latency comes from the second pass.

Quality is nDCG@10. Roughly: did the right answers show up near the top, on a 0 to 1 scale.

## Results

| nDCG@10 | Postgres | turbopuffer |
|---|---|---|
| Keyword | 0.147 | 0.253 |
| Vector | 0.397 | 0.399 |
| Hybrid (equal weights) | 0.324 | 0.363 |

| p50 latency | Postgres (local, no network) | turbopuffer (server time) | turbopuffer (from my laptop) |
|---|---|---|---|
| Keyword | 21.8 ms | 12 ms | 27.4 ms |
| Vector | 0.7 ms | 12 ms | 27.7 ms |
| Hybrid | 24.4 ms | 12 ms | 28.3 ms |

Full numbers (p90/p99, recall, cache temperature) are in `results/summary.json`.

## What I found

### Postgres keyword search fails quietly on real questions

The first thing most people write is `websearch_to_tsquery`, which ANDs every word together. On these 648 questions, 60.6% came back with zero results. People don't search in boolean logic - they type things like *"How to deposit a cheque issued to an associate in my business into my business account?"*

Switching the ANDs to ORs fixes the zero results, but two more problems show up.

Ranking: `ts_rank` counts how often your words show up in a doc, but it doesn't know that "cheque" is rare and "business" is everywhere. BM25 does (that's the IDF part). turbopuffer's BM25 scored 0.253 vs 0.147 on the same text - 72% better.

Cost: an OR query matches a lot. That cheque question matched 17,446 of the 57,638 docs (30%), and Postgres had to score every one of them before sorting - 31.9 ms. That number grows with the table. The plans are in `results/explain.txt`.

Here's what that looks like on one question - *"Is there a reason to buy a 0% yield bond?"*

- turbopuffer's #1 result: *"No, there isn't. There are a number of reasons that institutions buy these bonds but as an individual you're likely better off in a low-yield cash account..."*
- Postgres' #1 result: a long general essay on why bonds are a reasonable investment. None of the right answers made its top 10.

The same off-topic answer (*"The general answer to this is 'yes'..."*, about insurance for millionaires) came back #1 in Postgres for questions about LLC paperwork and investment scams too. It's long and full of common words, and without IDF, common words are enough to win.

There are Postgres extensions that add real BM25 (ParadeDB's pg_search, VectorChord-BM25). I didn't test them and they'd probably close a lot of this gap - but that's one more thing to install & run.

### Vector search is a tie

Same vectors in, same answers out - 0.397 vs 0.399. Checked against an exact brute-force search, both returned about 98% of the true nearest neighbors (98.1% pgvector, 98.0% turbopuffer).

One pgvector gotcha: the default `hnsw.ef_search` is 40, which only got 94.8%. I set it to 100. It also has to be at least as big as the number of results you ask for, or you silently get fewer rows back.

### Hybrid search isn't automatically better

I expected keyword + vector to beat vector alone. On this data it didn't, on either database. Equal-weight RRF pulled turbopuffer down from 0.399 to 0.363, and Postgres down to 0.324 since its keyword side is weaker.

Weighting the vector side helps: 2:1 got 0.380, 3:1 got 0.390, 5:1 got 0.400 - which is basically vector-only. turbopuffer does the fusion and weights server-side (`rerank_by=("RRF", {"weights": [...]})`), so trying this was a one-line change. In Postgres the fusion is a CTE I wrote and would have to maintain.

What I'd tell a customer: test hybrid on your own queries before turning it on. FiQA questions are long and conversational, which is where vectors do well. Product SKUs or error codes would probably flip this.

### Latency - Postgres wins at this size

57K docs fits in memory on a laptop, so pgvector answers in under a millisecond. turbopuffer's server took 12 ms at p50, plus about 15 ms of network from Redmond to Oregon. In production your app would sit in the same cloud region, so the 12 ms is the fair number to compare.

What I couldn't show is what turbopuffer is built for: data that doesn't fit in memory. Every query I ran came back "hot" (cached), even the first one after loading. turbopuffer's own site lists 14 ms warm vs 874 ms cold at p50 for a 10M-doc namespace, so a real test needs way more data or a namespace that's been sitting idle.

### Loading

Postgres was ready in 11.5s (4.6s COPY, 0.8s GIN index, 6.2s HNSW index). turbopuffer took 13.2s to write in 5,000-row batches and was searchable right away. Its index took about 6 more minutes to catch up, and until then queries brute-force the unindexed rows - so results are right, it's just more work per query.

Postgres used 330 MB on disk (118 MB of that is the HNSW index). turbopuffer counted 133 MB.

### Cost

Usage for this whole thing was about 20 cents - $0.13 of writes, under a cent for ~4,000 queries, and $0.04/month of storage. At this size the Launch plan's $16/month minimum *is* the cost.

Where it starts to matter is scale. HNSW wants its index in RAM, and at about 2 KB per doc that's ~20 GB per 10M docs, before counting the table itself. turbopuffer keeps data on object storage at $0.33/GB-month and caches what's being queried.

## What this doesn't show

- One dataset. FiQA is long, conversational finance questions. Short queries like names, SKUs or error codes would likely look different, especially for keyword search.
- Small scale. 57K docs fits in memory on a laptop. That's Postgres' best case and turbopuffer's least interesting one.
- No cold cache. Every turbopuffer query came back cached, so the object storage tradeoff never showed up in my numbers.
- Postgres on my laptop vs turbopuffer in the cloud. I report turbopuffer's server time to make that fairer, but it's not the same hardware.
- Built-in Postgres full-text search only. pg_search or VectorChord-BM25 would be the fairer keyword comparison.
- Defaults mostly. I didn't tune BM25 settings or HNSW build parameters on either side.

## Things I ran into

- fastembed's `parallel=0` starts one copy of the model per CPU core. 24 copies at ~3 GB each took down my 48 GB Mac. One process with a few threads used 1.6 GB and finished in under an hour.
- turbopuffer's pricing page says they don't offer migration tools. Loading from my files took a 75-line script (`bench/load_tpuf.py`). For pgvector users, a "point it at a table" importer would make a POC like this a lot faster.
- `ns.metadata()` shows indexing progress (`unindexed_rows`), which made it easy to know when to start timing.

## Run it yourself

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
mkdir -p data && curl -L -o data/fiqa.zip https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/fiqa.zip && unzip data/fiqa.zip -d data
createdb tpuf_bench && psql tpuf_bench -c "create extension vector"
cp .env.example .env   # add your turbopuffer API key
cd bench
../.venv/bin/python embed.py          # ~1 hour on a laptop CPU
../.venv/bin/python load_postgres.py
../.venv/bin/python load_tpuf.py
../.venv/bin/python run_bench.py      # pg + tp
../.venv/bin/python hybrid_weights.py
../.venv/bin/python report.py
```

## Next

- A cold-cache run at 10M+ docs, where the object storage design should actually show up
- turbopuffer's native embeddings + reranker vs my local model
- pg_search in Postgres for a fairer keyword comparison
