import sqlite3
from typing import Optional, Dict, Any
from src.common.config import settings
from src.common.logging_utils import setup_logger

logger = setup_logger("metadata_manager")

_CREATE_TABLE = """
CREATE TABLE IF NOT EXISTS documents (
    id TEXT PRIMARY KEY,
    title TEXT,
    authors TEXT,
    publication_year INTEGER,
    venue TEXT,
    arxiv_id TEXT,
    doi TEXT,
    abstract TEXT,
    file_path TEXT,
    status TEXT DEFAULT 'available'
);
"""

def _get_conn():
    conn = sqlite3.connect(str(settings.DB_PATH))
    conn.row_factory = sqlite3.Row
    conn.execute(_CREATE_TABLE)
    conn.commit()
    return conn


def add_document(doc: Dict[str, Any]) -> bool:
    try:
        with _get_conn() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO documents VALUES (?,?,?,?,?,?,?,?,?,?)",
                (doc.get("id"), doc.get("title"), doc.get("authors"), doc.get("publication_year"),
                 doc.get("venue"), doc.get("arxiv_id"), doc.get("doi"), doc.get("abstract"),
                 doc.get("file_path"), doc.get("status", "available"))
            )
        return True
    except Exception as e:
        logger.error(f"Failed to insert document: {e}")
        return False


def get_document(doc_id: str) -> Optional[Dict[str, Any]]:
    try:
        with _get_conn() as conn:
            row = conn.execute("SELECT * FROM documents WHERE id=?", (doc_id,)).fetchone()
            return dict(row) if row else None
    except Exception as e:
        logger.error(f"Failed to get document {doc_id}: {e}")
        return None
