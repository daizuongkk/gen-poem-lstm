"""Public Gemini adapter API."""
from .config import GeminiConfig, model_name
from .errors import GeminiAPIError, GenerationDeadlineExceeded, PoemValidationError
from .generator import generate_gemini

__all__ = [
    "generate_gemini", "model_name", "GeminiConfig", "GeminiAPIError",
    "GenerationDeadlineExceeded", "PoemValidationError",
]
