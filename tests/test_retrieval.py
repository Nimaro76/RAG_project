import numpy as np
import pytest

from app.chunking import Chunk
from app.config import get_settings
from app.embeddings import HashEmbedder, l2_normalize
from app.pipeline import RagPipeline
from app.retriever import reciprocal_rank_fusion
from app.store import BM25Index, SearchHit, VectorStore

CORPUS = "tests/fixtures/mini_corpus"


@pytest.fixture(scope="module")
def pipeline():
    settings = get_settings()
    settings.embedding_backend = "hash"
    settings.chunk_size = 80
    settings.chunk_overlap = 20
    return RagPipeline.build_from_directory(CORPUS, settings=settings, verbose=False)


# --- embeddings ----------------------------------------------------------


def test_embeddings_are_unit_length():
    vectors = HashEmbedder(dim=64).embed(["hello world", "another text"])
    norms = np.linalg.norm(vectors, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-5)


def test_embedding_is_deterministic():
    embedder = HashEmbedder(dim=64)
    assert np.allclose(embedder.embed(["same text"]), embedder.embed(["same text"]))


def test_similar_texts_score_higher_than_unrelated():
    embedder = HashEmbedder(dim=256)
    vectors = embedder.embed(
        [
            "transient local durability keeps samples for late joining subscriptions",
            "durability transient local late joining subscriptions samples",
            "colcon build packages select workspace install setup bash",
        ]
    )
    related = float(vectors[0] @ vectors[1])
    unrelated = float(vectors[0] @ vectors[2])
    assert related > unrelated


def test_l2_normalize_handles_zero_vector():
    """A chunk of pure punctuation embeds to zeros; it must not divide by zero."""
    out = l2_normalize(np.zeros((1, 8), dtype=np.float32))
    assert np.all(np.isfinite(out))


# --- vector store --------------------------------------------------------


def test_store_rejects_mismatched_lengths():
    with pytest.raises(ValueError):
        VectorStore([Chunk(text="a", source="s")], np.zeros((2, 4), dtype=np.float32))


def test_search_returns_results_ranked_by_score(pipeline):
    hits = pipeline.store.search(
        pipeline.embedder.embed(["transient local durability"])[0], top_k=3
    )
    assert len(hits) == 3
    scores = [h.score for h in hits]
    assert scores == sorted(scores, reverse=True)


def test_search_on_empty_store_returns_nothing():
    store = VectorStore([], np.zeros((0, 8), dtype=np.float32))
    assert store.search(np.zeros(8, dtype=np.float32)) == []


def test_top_k_larger_than_corpus_is_clamped(pipeline):
    hits = pipeline.store.search(
        pipeline.embedder.embed(["durability"])[0], top_k=10_000
    )
    assert len(hits) == len(pipeline.store)


def test_save_and_load_roundtrip(pipeline, tmp_path):
    path = tmp_path / "index.npz"
    pipeline.store.save(path)
    loaded = VectorStore.load(path)

    assert len(loaded) == len(pipeline.store)
    assert np.allclose(loaded.vectors, pipeline.store.vectors)
    assert loaded.chunks[0].text == pipeline.store.chunks[0].text


def test_load_missing_index_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        VectorStore.load(tmp_path / "nope.npz")


# --- BM25 ----------------------------------------------------------------


def test_bm25_finds_exact_symbol(pipeline):
    """Exact strings are what keyword search is for."""
    hits = BM25Index(pipeline.store.chunks).search("--packages-select", top_k=3)
    assert hits
    assert "packages" in hits[0].chunk.source


def test_bm25_ignores_unknown_terms(pipeline):
    assert BM25Index(pipeline.store.chunks).search("zzzzunknownzzzz") == []


# --- fusion --------------------------------------------------------------


def test_rrf_prefers_chunks_ranked_well_by_both():
    a = Chunk(text="a", source="a.md", chunk_index=0)
    b = Chunk(text="b", source="b.md", chunk_index=0)
    c = Chunk(text="c", source="c.md", chunk_index=0)

    ranking_one = [SearchHit(a, 0.9, 0), SearchHit(b, 0.8, 1)]
    ranking_two = [SearchHit(c, 5.0, 0), SearchHit(b, 4.0, 1)]

    fused = reciprocal_rank_fusion([ranking_one, ranking_two])
    # b is second in both lists; a and c are first in one and absent from the
    # other. Appearing in both should win.
    assert fused[0].chunk.id == b.id


def test_rrf_deduplicates():
    a = Chunk(text="a", source="a.md", chunk_index=0)
    fused = reciprocal_rank_fusion([[SearchHit(a, 1.0, 0)], [SearchHit(a, 1.0, 0)]])
    assert len(fused) == 1


# --- end to end ----------------------------------------------------------


@pytest.mark.parametrize("mode", ["vector", "bm25", "hybrid"])
def test_all_retrieval_modes_return_hits(mode):
    settings = get_settings()
    settings.embedding_backend = "hash"
    settings.retrieval_mode = mode
    pipe = RagPipeline.build_from_directory(CORPUS, settings=settings, verbose=False)

    result = pipe.search("how do I build only one package", top_k=3)
    assert result.hits
    assert result.mode == mode


def test_retrieval_finds_the_right_document(pipeline):
    result = pipeline.search("what is transient local durability", top_k=3)
    assert any("qos" in hit.chunk.source for hit in result.hits)


def test_context_respects_char_budget(pipeline):
    result = pipeline.search("durability", top_k=5)
    assert len(result.as_context(max_chars=300)) <= 300 + 200  # one block of slack


def test_echo_generation_needs_no_api_key(pipeline):
    pipeline.settings.generation_backend = "echo"
    answer, elapsed = pipeline.ask("what is volatile durability?")
    assert answer.citations
    assert elapsed >= 0


def test_no_hits_produces_a_refusal(pipeline):
    """The honest answer when retrieval finds nothing is 'I don't know'."""
    from app.generator import generate
    from app.retriever import RetrievalResult

    answer = generate("anything", RetrievalResult(hits=[], mode="hybrid"), pipeline.settings)
    assert "don't know" in answer.text.lower()
    assert answer.n_chunks == 0
