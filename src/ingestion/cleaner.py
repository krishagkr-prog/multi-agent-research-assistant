import re
from src.common.logging_utils import setup_logger

logger = setup_logger("cleaner")


class TextCleaner:
    """Cleans raw extracted text by removing artifacts, fixing hyphenation, etc."""

    @staticmethod
    def remove_headers_footers(text: str) -> str:
        lines = text.split("\n")
        cleaned = [line for line in lines if not re.match(r"^\s*\d+\s*$", line)]
        return "\n".join(cleaned)

    @staticmethod
    def repair_hyphenation(text: str) -> str:
        return re.sub(r"(\w)-\n(\w)", r"\1\2", text)

    @staticmethod
    def normalize_whitespace(text: str) -> str:
        text = re.sub(r"\n{3,}", "\n\n", text)
        return re.sub(r" {2,}", " ", text).strip()

    @classmethod
    def clean(cls, text: str) -> str:
        text = cls.remove_headers_footers(text)
        text = cls.repair_hyphenation(text)
        text = cls.normalize_whitespace(text)
        return text
