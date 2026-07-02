from src.audit.groundedness import GroundednessAuditor


def test_groundedness_pass():
    answer = "Transformers use self-attention [Source ID: c1] and replaced RNNs [Source ID: c2]."
    chunks = [{"chunk_id": "c1"}, {"chunk_id": "c2"}]
    report = GroundednessAuditor.audit_groundedness(answer, chunks)
    assert report["overall_status"] == "PASS"
    assert report["groundedness_score"] == 1.0


def test_groundedness_fail():
    answer = "Something with [Source ID: fake_id]."
    chunks = [{"chunk_id": "c1"}]
    report = GroundednessAuditor.audit_groundedness(answer, chunks)
    assert report["overall_status"] == "FAIL"
    assert "fake_id" in report["invalid_citations"]
