from pathlib import Path
from typing import List, Dict, Any
from src.ingestion.cleaner import TextCleaner
from src.common.logging_utils import setup_logger

logger = setup_logger("parser")


class PDFParser:
    """Extracts structured text blocks from PDF files using PyMuPDF."""

    @staticmethod
    def parse(pdf_path: str) -> List[Dict[str, Any]]:
        try:
            import fitz  # PyMuPDF
        except ImportError:
            logger.error("PyMuPDF not installed. Run: pip install pymupdf")
            return []

        blocks = []
        doc = fitz.open(pdf_path)
        for page_num, page in enumerate(doc, start=1):
            for block in page.get_text("blocks"):
                x0, y0, x1, y1, text, block_no, block_type = block
                if block_type != 0 or not text.strip():
                    continue
                cleaned = TextCleaner.clean(text)
                if not cleaned:
                    continue
                # Heuristic: short blocks at top of page are likely headers
                is_header = len(cleaned.split()) <= 10 and y0 < 150
                blocks.append({
                    "content": cleaned,
                    "page_number": page_num,
                    "is_header": is_header,
                    "bbox": (x0, y0, x1, y1),
                })
        doc.close()
        logger.info(f"Parsed {len(blocks)} blocks from {pdf_path}")
        return blocks
