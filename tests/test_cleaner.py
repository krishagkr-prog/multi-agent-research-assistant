from src.ingestion.cleaner import TextCleaner


def test_remove_headers_footers():
    text = "Some text\n  42  \nMore text"
    cleaned = TextCleaner.remove_headers_footers(text)
    assert "42" not in cleaned
    assert "Some text" in cleaned


def test_repair_hyphenation():
    text = "trans-\nformers"
    assert TextCleaner.repair_hyphenation(text) == "transformers"


def test_normalize_whitespace():
    text = "hello   world\n\n\n\nfoo"
    cleaned = TextCleaner.normalize_whitespace(text)
    assert "   " not in cleaned
    assert "\n\n\n" not in cleaned
