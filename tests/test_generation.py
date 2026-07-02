from src.generation.prompt_builder import PromptBuilder
from src.generation.mock import MockGenerator


def test_prompt_builder():
    chunks = [
        {"chunk_id": "c1", "content": "Attention is all you need."},
        {"chunk_id": "c2", "content": "Transformers replaced RNNs."},
    ]
    prompt = PromptBuilder.build_prompt("What are transformers?", chunks)
    assert "[Source ID: c1]" in prompt
    assert "[Source ID: c2]" in prompt
    assert "What are transformers?" in prompt


def test_mock_generator():
    gen = MockGenerator()
    out = gen.generate("test prompt")
    assert isinstance(out, str)
    assert len(out) > 0
