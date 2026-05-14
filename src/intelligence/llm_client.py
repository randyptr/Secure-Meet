import ollama

from src.config import OLLAMA_BASE_URL, OLLAMA_MODEL, LLM_TEMPERATURE, LLM_MAX_TOKENS
from src.utils.logging_setup import get_logger

logger = get_logger(__name__)


class LLMConnectionError(Exception):
    pass


class LLMModelNotFoundError(Exception):
    pass


class LLMClient:
    def __init__(self):
        self.base_url = OLLAMA_BASE_URL
        self.model = OLLAMA_MODEL
        self.client = ollama.Client(host=self.base_url)

    def check_health(self):
        try:
            models = self.client.list()
            model_names = [m.get("model", m.get("name", "")) for m in models.get("models", [])]
            if self.model not in model_names and not any(self.model in n for n in model_names):
                raise LLMModelNotFoundError(
                    f"Model '{self.model}' not found. Run: ollama pull {self.model}"
                )
            return True
        except (LLMModelNotFoundError, LLMConnectionError):
            raise
        except Exception as e:
            raise LLMConnectionError(
                f"Cannot connect to Ollama at {self.base_url}. Is it running?\nError: {e}"
            )

    def generate(self, system_prompt, user_prompt, temperature=None):
        if temperature is None:
            temperature = LLM_TEMPERATURE
        response = self.client.chat(
            model=self.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            options={"temperature": temperature, "num_predict": LLM_MAX_TOKENS},
            stream=False,
        )
        return response["message"]["content"]
