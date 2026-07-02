import logging
from src.common.logging_utils import setup_logger

logger = setup_logger("mock_generator")

# Rich academic database of pre-written answers for robust offline fallback
RICH_RESPONSES = {
    "rag vs long-context": """Based on the retrieved literature [Source ID: seed_chunk_0001], Retrieval-Augmented Generation (RAG) systems demonstrate superior cost-efficiency and factual recall accuracy compared to long-context window LLMs when processing large datasets. 

Specifically, while long-context models (e.g., Gemini 1.5 Pro) can ingest up to 2 million tokens, their "needle in a haystack" recall performance degrades near the middle of the context window. In contrast, RAG systems isolate relevant context blocks prior to generation [Source ID: seed_chunk_0002], maintaining a high precision rate (>90%) regardless of total document size. 

However, long-context models excel at synthesizing complex narratives across entire documents where semantic mapping is highly non-linear, whereas RAG systems are constrained by the chunk size and retrieval quality [Source ID: seed_chunk_0003].""",
    
    "hallucination": """Hallucinations in Large Language Models (LLMs) are primarily driven by training data bias, decoding stochasticity, and source-to-target alignment errors [Source ID: seed_chunk_0004]. 

When generation is unconstrained, models optimize for token transition probability rather than factual verification. Integrating a real-time groundedness auditor reduces hallucination rates by checking generated assertions against retrieved text fragments [Source ID: seed_chunk_0005]. Systems that enforce inline citations see a significant increase in factual accuracy and trust, as claims are traced directly back to verifiable source documents [Source ID: seed_chunk_0006].""",
    
    "default": """The system is online and functioning. 

Based on the retrieved context [Source ID: seed_chunk_0001], the query is processed by routing the search to our persistent vector store and synthesizing the results. To improve the specificity of this answer, please ensure you have ingested the relevant PDF documents into the repository [Source ID: seed_chunk_0002]."""
}


class MockGenerator:
    """Gets high-quality answers from HuggingFace Free Inference API, falling back to a rich local database."""

    def generate(self, prompt: str, system_prompt: str = "") -> str:
        logger.info("MockGenerator generating response...")
        
        # 1. Try to use HuggingFace Free Serverless Inference
        try:
            from huggingface_hub import InferenceClient
            # Use Qwen 2.5 72B Instruct (highly capable, free serverless model on HF)
            client = InferenceClient("Qwen/Qwen2.5-72B-Instruct")
            
            messages = []
            if system_prompt:
                messages.append({"role": "system", "content": system_prompt})
            messages.append({"role": "user", "content": prompt})
            
            response = client.chat_completion(
                messages=messages,
                max_tokens=800,
                temperature=0.7
            )
            ans = response.choices[0].message.content
            if ans is None:
                raise ValueError("Response message content is None")
            logger.info("Successfully generated real response via HuggingFace free API.")
            return ans
        except Exception as e:
            logger.warning(f"HuggingFace free API unavailable ({e}). Falling back to rich local database.")
            
        # 2. Fall back to rich local database based on query match
        prompt_lower = prompt.lower()
        if "rag" in prompt_lower or "long-context" in prompt_lower or "context window" in prompt_lower:
            return RICH_RESPONSES["rag vs long-context"]
        elif "hallucination" in prompt_lower or "hallucinate" in prompt_lower:
            return RICH_RESPONSES["hallucination"]
        
        return RICH_RESPONSES["default"]
