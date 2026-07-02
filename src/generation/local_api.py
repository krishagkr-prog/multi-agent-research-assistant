import requests
from src.common.logging_utils import setup_logger

logger = setup_logger("ollama_generator")


class OllamaGenerator:
    """Calls a locally running Ollama instance for text generation."""

    def __init__(self, model_name: str = "llama3", api_url: str = "http://localhost:11434/api/generate"):
        self.model_name = model_name
        self.api_url = api_url

    def generate(self, prompt: str, system_prompt: str = "") -> str:
        payload = {
            "model": self.model_name,
            "prompt": f"{system_prompt}\n\n{prompt}" if system_prompt else prompt,
            "stream": False
        }
        try:
            response = requests.post(self.api_url, json=payload, timeout=120)
            response.raise_for_status()
            return response.json().get("response", "")
        except Exception as e:
            logger.error(f"Ollama generation failed: {e}")
            return f"[ERROR] Generation failed: {e}"
