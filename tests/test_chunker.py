from src.ingestion.chunker import ChunkGenerator


def test_generate_chunks():
    blocks = [
        {"content": "Introduction to Transformers", "page_number": 1, "is_header": True},
        {"content": "Self-attention is a mechanism that allows each token to attend to all other tokens in the sequence. " * 5,
         "page_number": 1, "is_header": False},
        {"content": "Related Work", "page_number": 2, "is_header": True},
        {"content": "Prior work has explored RNNs and LSTMs for sequence modeling tasks. " * 3,
         "page_number": 2, "is_header": False},
    ]

    chunks = ChunkGenerator.generate_chunks("test_doc", blocks, chunk_size=200, chunk_overlap=30)
    assert len(chunks) > 0
    assert all("chunk_id" in c for c in chunks)
    assert all("content" in c for c in chunks)
    # Headers should not appear as chunk content
    assert all("Introduction to Transformers" not in c["content"] for c in chunks)
