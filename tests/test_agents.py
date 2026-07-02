from src.agentic.agents.verifier import verifier_node


def test_verifier_pass():
    state = {
        "current_hypothesis": "Attention works well [Source ID: c1] for NLP [Source ID: c2].",
        "retrieved_documents": [{"chunk_id": "c1"}, {"chunk_id": "c2"}],
    }
    out = verifier_node(state)
    assert out["missing_citations"] is False
    assert "UNVERIFIED" not in out["verified_answer"]


def test_verifier_fail_no_citations():
    state = {
        "current_hypothesis": "Attention works well for NLP.",
        "retrieved_documents": [{"chunk_id": "c1"}],
    }
    out = verifier_node(state)
    assert out["missing_citations"] is True
