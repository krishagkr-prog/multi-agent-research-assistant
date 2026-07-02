import json
from pathlib import Path
from src.evaluation.telemetry import ExperimentLogger


def test_telemetry_logs(tmp_path):
    log_file = tmp_path / "runs.jsonl"
    logger = ExperimentLogger()
    logger.log_path = log_file

    logger.log_run(
        query="test query", retrieved_chunk_ids=["c1"],
        response="test response", latency_ms=42.0,
        groundedness_score=1.0, audit_status="PASS"
    )

    lines = log_file.read_text().strip().split("\n")
    assert len(lines) == 1
    record = json.loads(lines[0])
    assert record["query"] == "test query"
    assert record["latency_ms"] == 42.0
