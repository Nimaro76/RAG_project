# How RAG works, step by step

This file explains the whole system in plain terms. Each section points at the
file that implements it, so you can read the explanation and the code together.

If you already work with perception pipelines, one framing may help: RAG is a
sensing problem. Retrieval is the sensor, and the LLM is the estimator that
fuses what the sensor returned. A bad sensor cannot be fixed by a clever
estimator. Most RAG systems fail in retrieval, not in generation.

---

## The problem RAG solves

An LLM knows what was in its training data, up to some cutoff date. It does not
know your documentation, your internal wiki, or anything written last week. If
you ask anyway, it does not say "I have not read that". It produces something
that reads correctly and may be wrong.

Two ways to fix this:

1. **Fine-tuning** — keep training the model on your documents. Expensive, slow
   to update, and it still does not give you a source to check.
2. **RAG (Retrieval-Augmented Generation)** — leave the model alone. When a
   question arrives, search your documents, paste the best passages into the
   prompt, and tell the model to answer only from those passages.

RAG wins for documentation because documents change. Adding a new page means
re-running an index, not retraining a model. And because you know which
passages went into the prompt, you can show the user where the answer came
from.

The whole system is this:

```
INGEST (slow, offline, runs when documents change)
  documents ──chunk──> pieces ──embed──> vectors ──> index

QUERY (fast, runs per question)
  question ──embed──> vector ──search──> top-k pieces ──prompt──> answer
```

---

## Step 1: Chunking (`app/chunking.py`)

You cannot put a whole 5000-word page into the prompt, and you would not want
to. So documents get split into pieces of a few hundred words.

**Why not just index whole pages?** An embedding is one vector per piece of
text. Embedding a whole page produces a vector that is the average of every
topic on that page. Averages match nothing in particular. Small pieces give
sharp vectors.

**Why not tiny pieces then?** Because a piece that says "it must be set to 10"
is useless on its own — set what to 10?

So chunking is a trade-off between precision and context. Two things help:

- **Overlap.** Neighbouring chunks share some words (40 by default). A sentence
  sitting on a boundary then survives in at least one chunk instead of being
  cut in half in both.
- **Split on headings first.** The code finds section headings (Markdown `##`
  and reStructuredText underlines) and chunks inside each section. This keeps a
  chunk within one topic. Each chunk also carries its heading, so the text the
  model sees says which section it came from.

Chunk size is measured in words here, not tokens, to keep the file
dependency-free. One English word is roughly 1.3 tokens, so 200 words is about
260 tokens.

**This is a tunable, not a constant.** The sweep in `eval/` exists to measure
it rather than guess.

---

## Step 2: Embeddings (`app/embeddings.py`)

An embedding model turns text into a list of numbers — a vector, typically 384
to 1536 long. It is trained so that texts with similar meaning end up pointing
in similar directions.

That is what makes the search "semantic". A user asking *"how do nodes find
each other?"* can match a document that says *"discovery happens automatically
through the middleware"*, with no words in common.

**Cosine similarity.** To compare two vectors you measure the angle between
them, not the distance. Two texts about the same thing point the same way even
if one is much longer. The code normalises every vector to length 1 up front
(`l2_normalize`), and once that is done, the cosine is just the dot product.
So search becomes one matrix multiply.

Three interchangeable backends are provided:

| Backend | What it is | When to use it |
|---|---|---|
| `hash` | Hashes words into buckets and counts them. No model at all. | Tests and CI. Fast, deterministic, no key. Matches words, **not** meaning. |
| `local` | `sentence-transformers` on your own machine. | Development. Free, private, offline. |
| `openai` | OpenAI or Azure OpenAI embedding API. | Production, if you prefer a hosted model. |

They all satisfy the same three-line interface, which is the real point: the
pipeline does not care where vectors come from.

**The most common RAG bug lives here.** The query must go through the *same*
embedding model as the documents. Two different models produce two unrelated
coordinate systems, and every result becomes noise. If you change the embedding
model, you must rebuild the index.

---

## Step 3: The vector store (`app/store.py`)

Storing the vectors and searching them. This is a vector database in about 120
lines of numpy:

```python
scores = self.vectors @ query_vector      # cosine similarity for every chunk
top    = np.argpartition(-scores, k)[:k]  # the k best, without sorting all n
```

Real vector databases (Qdrant, FAISS, pgvector) add approximate nearest
neighbour indexes, persistence, filtering and sharding. But the core operation
is exactly the two lines above.

**Why brute force is fine here.** 5,000 chunks × 384 dimensions is a 7 MB
matrix. Multiplying it takes about a millisecond. An approximate index only
starts to pay off in the millions of vectors, and it costs you some recall.
Reach for a real database when the corpus stops fitting in memory — not before.

`argpartition` is worth knowing: it finds the k largest values in O(n) without
sorting the rest, then you sort only those k.

### BM25, in the same file

`BM25Index` is classic keyword search. It scores a chunk by how often the
query's words appear in it, with three corrections:

- rare words count for more than common ones (the *idf* term);
- a word appearing 20 times is not 20× better than once (*saturation*, `k1`);
- long chunks are penalised so they do not win by sheer length (`b`).

**Why keep keyword search when you have embeddings?** Because embeddings are
bad at exact strings. Ask about `--packages-select` or `rclcpp::QoS` and the
embedding sees a vague blur of "something technical". BM25 matches it exactly.
Documentation is full of such symbols.

---

## Step 4: Retrieval (`app/retriever.py`)

This step decides whether your system works. If the right chunk is not
retrieved here, nothing downstream can fix it — the model simply does not have
the fact. That is why the evaluation measures retrieval on its own.

Three modes: `vector`, `bm25`, and `hybrid` (both).

**Reciprocal Rank Fusion** merges the two ranked lists. The problem: a cosine
score of 0.42 and a BM25 score of 11.3 are not comparable — different scales,
different meanings. RRF solves it by throwing the scores away and using only
the positions:

```
score(chunk) = Σ over retrievers of  1 / (k + rank_in_that_list)     (k ≈ 60)
```

A chunk that both retrievers rank highly wins. A chunk that one retriever loves
and the other has never heard of still scores reasonably. It needs no tuning
and no score calibration, which is why it is the standard choice.

On the measured numbers in this repo, hybrid beats either retriever alone by a
wide margin. See the README table.

---

## Step 5: Generation (`app/generator.py`)

Now the prompt. It does three jobs, and each one is there for a reason:

1. **"Answer only from the context."** Without this, the model falls back on
   what it half-remembers from training, and you get confident wrong answers
   that are hard to spot.
2. **"If the context is not enough, say you don't know."** This is what
   actually stops invention. A model with no way out will guess. Give it a
   legal escape hatch and it takes it.
3. **"Cite the passage number you used."** Makes the answer checkable by a
   human, and gives the evaluation something to score.

There is an `echo` backend that skips the LLM and returns the retrieved
passages. It means you can run, test and demo the whole service — and measure
retrieval — with no API key and no cost.

---

## Step 6: Evaluation (`eval/`)

This is the step most tutorials skip, and the one that matters most in a real
job. Without it, "improving" a RAG system is just moving knobs and hoping.

`eval/questions.yaml` holds the gold set: a question, the document(s) that
actually contain the answer, and a short reference answer.

### Retrieval metrics — free, instant, no LLM

- **hit_rate@k** — in what fraction of questions does a correct document appear
  in the top k? This is the ceiling on everything else.
- **MRR** (mean reciprocal rank) — 1/position of the first correct document.
  1.0 if it was first, 0.5 if second. Hit rate says *whether* you found it;
  MRR says whether you ranked it well.

### Answer metrics — need an LLM (`eval/judge.py`)

You cannot score free text with string matching: "use `ros2 param set`" and
"you set it with the `ros2 param set` command" are the same answer. So a second
LLM call grades the first. Two separate scores:

- **Faithfulness** — is every claim in the answer supported by the retrieved
  context? This is the hallucination check. It is judged *without* showing the
  reference answer, because an answer can be right and still unfaithful — the
  model knew it from training, not from your documents. That is a bug you want
  to see.
- **Correctness** — does the answer match the reference? Judged *without* the
  context, so convincing-looking passages cannot talk the judge into accepting
  a wrong answer.

**Be honest about the limits of LLM judges:** they favour long, confident
answers, they agree with human raters roughly 80% of the time, and a judge from
the same model family as the generator tends to be generous to it. Use the
numbers as a regression signal between runs, not as truth.

### Negative questions

The gold set includes questions the corpus cannot answer. The only correct
response is "I don't know". Most evaluation sets leave these out, and then
nobody notices the system invents answers for anything outside the corpus.

### The sweep

`make sweep` rebuilds the index under several chunking and retrieval settings
and prints a comparison table. This is what turns a demo into evidence: it
shows which choices matter and by how much, instead of claiming the defaults
are good.

### Why the evaluation earns its keep

A worked example from building this repo. Manual testing showed Sphinx
navigation pages — bodies that are nothing but lists of page paths — ranking
above real content for build questions. Obvious problem, obvious fix: filter
those chunks out.

Measured, the filter made things worse (MRR 0.542 → 0.514). The reason is the
interesting part: the heuristic counted hyphenated words as path-like, and
ordinary prose in this corpus cites filenames such as
`Creating-Your-First-ROS2-Package`. The filter was deleting answers. Tightening
it to require a literal `/` cut the damage to 0.528 — still worse than doing
nothing.

Without the gold set, that filter ships, looks sensible in review, and quietly
costs accuracy forever. The code is still in `app/chunking.py`, switched off,
with the numbers in its docstring.

This is the habit worth taking from the whole project: in RAG, changes that
sound obviously right are often wrong, because the effect runs through a
retrieval step nobody can eyeball. Measure, keep the negative results, and only
then tune.

---

## What is deliberately missing

Worth knowing, and worth saying in an interview — the gap between this and a
production system:

- **Re-ranking.** A cross-encoder re-scores the top 20 candidates and reorders
  them. Usually the single biggest quality gain after hybrid search, at the
  cost of latency.
- **Query rewriting.** Rewriting a vague or conversational question into a good
  search query before retrieval, and handling follow-up questions that depend
  on earlier turns.
- **A real vector database** with filtering (by product version, by document
  date) and incremental updates instead of a full rebuild.
- **Chunk-level access control.** In an enterprise, who is asking determines
  what may be retrieved. This has to happen at retrieval time, not by asking
  the model to keep secrets.
- **Caching** of embeddings and of repeated questions.
- **Production tracing.** LangFuse or similar, logging every query, the chunks
  retrieved, and the answer, so you can debug complaints and build your
  evaluation set from real usage instead of guesses.

---

## Suggested reading order

1. `app/chunking.py` — small and self-contained.
2. `app/embeddings.py` — the `HashEmbedder` shows exactly what a vector is.
3. `app/store.py` — the two lines that are the whole search.
4. `app/retriever.py` — where the quality actually comes from.
5. `app/generator.py` — the prompt and why each rule exists.
6. `eval/run_eval.py` — how you know any of it works.

Then run `make sweep` and change something in `questions.yaml` to see the
numbers move.
