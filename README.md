# RAG Docs Assistant

Question answering over a technical documentation corpus, with citations,
hybrid retrieval and a measured evaluation pipeline.

Built without LangChain on purpose: chunking, embeddings, the vector store,
BM25 and rank fusion are all implemented here in readable numpy, so the
mechanics are visible rather than hidden behind a framework. See
[LEARN.md](LEARN.md) for a step-by-step explanation of how RAG works, mapped to
the files.

The default corpus is the [ROS 2 documentation](https://github.com/ros2/ros2_documentation)
(~340 pages, ~5,200 chunks). Point `CORPUS_DIR` at any folder of `.md`, `.rst`
or `.txt` files to use your own.

---

## Quick start

```bash
pip install -r requirements-dev.txt
make corpus     # download the ROS 2 docs (~1 min)
make ingest     # build the index
make serve      # http://localhost:8000/docs
```

No API key is needed: the defaults use the `hash` embedder and `echo`
generation, which run the whole pipeline offline. To get real answers, copy
`.env.example` to `.env` and set `EMBEDDING_BACKEND=local` (free, runs on your
machine) or `openai`, plus `GENERATION_BACKEND=openai`.

```bash
curl -X POST localhost:8000/ask -H 'content-type: application/json' \
  -d '{"question": "What is the difference between volatile and transient local durability?"}'
```

With Docker:

```bash
docker compose run --rm ingest    # build the index into ./data
docker compose up                 # serve it
```

---

## Results

Measured on 14 gold questions against the full ROS 2 corpus (5,192 chunks),
`make sweep`. `hit_rate@5` is the fraction of questions where a correct
document appears in the top 5; MRR rewards ranking it higher.

| chunk_size | overlap | retrieval | hit_rate@5 | MRR |
|---|---|---|---|---|
| 120 | 20 | vector | 0.58 | 0.357 |
| 200 | 40 | vector | 0.50 | 0.329 |
| 400 | 80 | vector | 0.58 | 0.346 |
| 200 | 40 | bm25 | 0.67 | 0.503 |
| **200** | **40** | **hybrid** | **0.83** | **0.542** |
| 200 | 0 | hybrid | 0.83 | 0.493 |

What this says:

- **Hybrid retrieval is the single biggest win**: 0.83 vs 0.50 for vector
  alone and 0.67 for keywords alone. Neither retriever is good enough by
  itself on technical documentation.
- **Overlap does not change hit rate but improves ranking** (MRR 0.542 vs
  0.493). It moves the right chunk higher, it does not find new ones.
- **Chunk size matters less than the retrieval mode**, so it is the wrong knob
  to spend time on first.

These numbers use the `hash` embedder, which matches words rather than meaning
— that is why vector-only scores low here, and it is a fair baseline rather
than a flattering one. Switching to `EMBEDDING_BACKEND=local` raises the
vector and hybrid rows; rerun `make sweep` to see your own numbers.

The two questions hybrid still misses are both paraphrase questions with no
shared vocabulary, which is exactly the failure mode a real embedding model
fixes.

### A negative result, kept on purpose

Manual testing showed Sphinx navigation pages — bodies that are just lists of
page paths — ranking above real content for build questions. The obvious fix
was a filter to drop those chunks. Measured against the gold set, it made
things worse:

| variant | chunks | hit_rate@5 | MRR |
|---|---|---|---|
| no filter (default) | 5,192 | 0.83 | **0.542** |
| drop path-like chunks, threshold 0.30 | 5,174 | 0.83 | 0.514 |
| tightened: require a literal `/`, threshold 0.50 | 5,187 | 0.83 | 0.528 |

The first version counted hyphenated words as path-like, and this corpus cites
filenames such as `Creating-Your-First-ROS2-Package` in ordinary prose — so the
filter was deleting answers. Tightening it cut the damage but never turned
positive.

So the filter ships off by default (`FILTER_NAVIGATION=1` to try it), with the
numbers written down. A plausible cleaning step that nobody measured is exactly
how RAG systems quietly get worse, and "the obvious fix did not work" is worth
more in a repository than a win that was never checked.

---

## API

| Endpoint | What it does |
|---|---|
| `GET /health` | Liveness plus index state, chunk count, active backends. |
| `POST /search` | Retrieval only, no LLM. Use it to debug why an answer went wrong. |
| `POST /ask` | Full answer with citations and latency. |

OpenAPI docs at `/docs`.

---

## How it is put together

```
app/
  chunking.py    STEP 1  split documents on headings, with overlap
  embeddings.py  STEP 2  text -> vectors (hash / local / openai backends)
  store.py       STEP 3  numpy cosine search + BM25 keyword index
  retriever.py   STEP 4  vector / bm25 / hybrid with reciprocal rank fusion
  generator.py   STEP 5  grounded prompt, refusal, citations
  pipeline.py            wires the steps together
  api.py                 FastAPI service
eval/
  questions.yaml         gold set, including negative questions
  judge.py               LLM-as-a-Judge: faithfulness and correctness
  run_eval.py            metrics, config sweep, CI quality gate
```

### Choices worth explaining

**Hybrid retrieval.** Embeddings handle paraphrase; BM25 handles exact symbols
like `--packages-select` and `rclcpp::QoS`, which embeddings blur. The two
score scales are not comparable, so they are merged with reciprocal rank
fusion, which uses only positions.

**Brute-force vector search.** 5,192 chunks is a 7 MB matrix; one matrix
multiply is about a millisecond. An approximate index would add complexity and
lose recall for no gain at this size. Swap `VectorStore` for Qdrant or pgvector
when the corpus stops fitting in memory.

**Separate retrieval and answer metrics.** If the right chunk was never
retrieved, no prompt can produce the fact. Measuring them together hides which
half is broken.

**Negative questions in the gold set.** Questions the corpus cannot answer,
where the only correct response is "I don't know". Without these, nothing
catches a system that invents answers off-corpus.

**Pluggable backends everywhere.** Embeddings and generation each have an
offline backend, so tests and CI run with no API key and no cost, and the
OpenAI/Azure switch is one environment variable.

---

## Development

```bash
make test     # 33 unit tests, no network, no API key
make eval     # retrieval metrics on the real corpus
make sweep    # the comparison table above
make lint
```

CI (`.github/workflows/ci.yml`) runs lint and tests, builds the Docker image
and checks its health endpoint, and runs the retrieval evaluation as a quality
gate: a change that drops `hit_rate@5` below 0.75 fails the build.

---

## Limitations

No re-ranking, no query rewriting, no conversation memory, full index rebuilds
rather than incremental updates, and no chunk-level access control. LEARN.md
explains what each of those would add and when it becomes worth the cost.

## Licence

MIT. The ROS 2 documentation used as a corpus is Apache-2.0 and is downloaded,
not redistributed here.
