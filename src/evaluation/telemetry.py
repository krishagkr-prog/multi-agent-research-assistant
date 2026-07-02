import json
import time
from typing import List, Dict, Any, Optional
from src.common.config import settings
from src.common.logging_utils import setup_logger

logger = setup_logger("telemetry")


class ExperimentLogger:
    """Appends structured experiment runs to a JSONL log file."""

    def __init__(self):
        self.log_path = settings.RUNS_LOG_PATH
        self.log_path.parent.mkdir(parents=True, exist_ok=True)

    def log_run(
        self,
        query: str,
        retrieved_chunk_ids: List[str],
        response: str,
        latency_ms: float,
        groundedness_score: float,
        audit_status: str,
        additional_metadata: Optional[Dict[str, Any]] = None
    ) -> None:
        record = {
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "query": query,
            "retrieved_chunk_ids": retrieved_chunk_ids,
            "response_snippet": response[:200],
            "latency_ms": round(latency_ms, 2),
            "groundedness_score": groundedness_score,
            "audit_status": audit_status,
            **(additional_metadata or {})
        }
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")
        logger.info(f"Run logged — latency={latency_ms:.1f}ms  groundedness={groundedness_score:.2f}")
