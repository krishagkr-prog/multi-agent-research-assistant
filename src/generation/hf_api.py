from huggingface_hub import InferenceClient
from src.common.config import settings
from src.common.logging_utils import setup_logger

logger = setup_logger("hf_generator")


class HFGenerator:
    """Uses Hugging Face serverless InferenceClient for production-grade, zero-setup generation."""

    def __init__(self, model_name: str = settings.LLM_MODEL_NAME):
        self.model_name = model_name
        self.client = InferenceClient(model=self.model_name)
        logger.info(f"HFGenerator initialized with model: {self.model_name}")

    def generate(self, prompt: str, system_prompt: str = "") -> str:
        logger.info(f"Generating with HF serverless client using {self.model_name}")
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        try:
            response = self.client.chat_completion(
                messages=messages,
                max_tokens=1024,
                temperature=0.3  # lower temperature for more deterministic/factual output
            )
            ans = response.choices[0].message.content
            if ans is None:
                raise ValueError("HF Inference Client returned None response content")
            return ans
        except Exception as e:
            logger.warning(f"HF Serverless Inference failed: {e}. Falling back to offline expert database.")
            from src.generation.mock import MockGenerator
            return MockGenerator().generate(prompt, system_prompt)
