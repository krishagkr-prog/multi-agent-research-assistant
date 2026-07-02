import gc
import os
import shutil
import pytest
from src.vector_store.chroma_store import ChromaVectorStore


@pytest.fixture
def chroma_dir(tmp_path):
    d = tmp_path / "chroma_test"
    yield str(d)
    gc.collect()
    shutil.rmtree(d, ignore_errors=True)


def test_chroma_add_and_search(chroma_dir):
    store = ChromaVectorStore(collection_name="test", persist_directory=chroma_dir)

    ids = ["v1", "v2", "v3"]
    vecs = [[0.9, 0.1], [0.1, 0.9], [0.5, 0.5]]
    payloads = [
        {"doc_id": "d1", "text": "Transformers use self-attention"},
        {"doc_id": "d1", "text": "BERT is bidirectional"},
        {"doc_id": "d2", "text": "GPT is autoregressive"},
    ]

    assert store.add_vectors(ids, vecs, payloads) is True

    results = store.search([1.0, 0.0], top_k=2)
    assert len(results) == 2
    assert results[0]["id"] == "v1"

    filtered = store.search([1.0, 0.0], top_k=2, filter_dict={"doc_id": "d2"})
    assert len(filtered) == 1
    assert filtered[0]["id"] == "v3"
