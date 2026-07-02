from src.embedding.mock import MockEmbedder


def test_dimension():
    e = MockEmbedder(dimension=128)
    vec = e.embed_text("hello world")
    assert len(vec) == 128


def test_determinism():
    e = MockEmbedder()
    assert e.embed_text("test") == e.embed_text("test")


def test_batch():
    e = MockEmbedder(dimension=64)
    vecs = e.embed_batch(["a", "b", "c"])
    assert len(vecs) == 3
    assert all(len(v) == 64 for v in vecs)
