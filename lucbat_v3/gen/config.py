"""Environment configuration; no third-party dependencies or import-time side effects."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping

API_ROOT = "https://generativelanguage.googleapis.com/v1beta/models/"
DEFAULT_MODEL = "gemini-3.5-flash-lite"
DEFAULT_FALLBACK_MODEL = "gemini-3.8-flash"


def _environment() -> dict[str, str]:
    values: dict[str, str] = {}
    path = Path(__file__).resolve().parents[2] / ".env"
    try:
        for raw in path.read_text(encoding="utf-8-sig").splitlines():
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("export "):
                line = line[7:].lstrip()
            key, sep, value = line.partition("=")
            key, value = key.strip(), value.strip()
            if not sep or not key.isidentifier():
                continue
            if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
                value = value[1:-1]
            values[key] = value
    except FileNotFoundError:
        pass
    values.update(os.environ)
    return values


def _integer(env: Mapping[str, str], key: str, default: int, low: int, high: int) -> int:
    try:
        value = int(env.get(key, str(default)))
    except ValueError:
        raise ValueError(f"{key} phải là số nguyên từ {low} đến {high}.") from None
    if not low <= value <= high:
        raise ValueError(f"{key} phải nằm trong khoảng {low}–{high}.")
    return value


def _boolean(env: Mapping[str, str], key: str, default: bool) -> bool:
    value = env.get(key, str(default)).strip().lower()
    if value in {"true", "1", "yes", "on"}:
        return True
    if value in {"false", "0", "no", "off"}:
        return False
    raise ValueError(f"{key} phải là true hoặc false.")


@dataclass(frozen=True)
class GeminiConfig:
    api_key: str = field(repr=False)
    model: str = DEFAULT_MODEL
    fallback_model: str = DEFAULT_FALLBACK_MODEL
    max_attempts: int = 4
    request_timeout_seconds: int = 180
    total_timeout_seconds: int = 240
    max_retry_delay_seconds: int = 30
    generation_rounds: int = 2
    repair_rounds: int = 3
    strict: bool = True
    fallback_on_validation_failure: bool = False

    def __post_init__(self):
        bounds = {
            "max_attempts": (1, 10), "request_timeout_seconds": (1, 600),
            "total_timeout_seconds": (1, 3600), "max_retry_delay_seconds": (1, 120),
            "generation_rounds": (1, 10), "repair_rounds": (0, 10),
        }
        for name, (low, high) in bounds.items():
            value = getattr(self, name)
            if type(value) is not int or not low <= value <= high:
                raise ValueError(f"{name} must be an integer within {low}–{high}.")
        if not self.model.strip():
            raise ValueError("model must not be blank.")
        if type(self.strict) is not bool or type(self.fallback_on_validation_failure) is not bool:
            raise ValueError("Validation switches must be boolean.")

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> GeminiConfig:
        env = _environment() if env is None else env
        return cls(
            api_key=env.get("GEMINI_API_KEY", "").strip(),
            model=env.get("GEMINI_MODEL", DEFAULT_MODEL).strip() or DEFAULT_MODEL,
            fallback_model=env.get("GEMINI_FALLBACK_MODEL", DEFAULT_FALLBACK_MODEL).strip(),
            max_attempts=_integer(env, "GEMINI_MAX_ATTEMPTS", 4, 1, 10),
            request_timeout_seconds=_integer(env, "GEMINI_REQUEST_TIMEOUT_SECONDS", 180, 1, 600),
            total_timeout_seconds=_integer(env, "GEMINI_TOTAL_TIMEOUT_SECONDS", 240, 1, 3600),
            max_retry_delay_seconds=_integer(env, "GEMINI_MAX_RETRY_DELAY_SECONDS", 30, 1, 120),
            generation_rounds=_integer(env, "GEMINI_GENERATION_ROUNDS", 2, 1, 10),
            repair_rounds=_integer(env, "GEMINI_REPAIR_ROUNDS", 3, 0, 10),
            strict=_boolean(env, "GEMINI_STRICT_VALIDATION", True),
            fallback_on_validation_failure=_boolean(env, "GEMINI_FALLBACK_ON_VALIDATION_FAILURE", False),
        )


def model_name() -> str:
    return _environment().get("GEMINI_MODEL", DEFAULT_MODEL).strip() or DEFAULT_MODEL
