"""Independent Gemini generation entry point; no LSTM model imports."""
from __future__ import annotations

from dataclasses import asdict, replace
from lucbat_v3.taxonomy import content_plan, default_keywords, route
from .client import GeminiClient
from .config import GeminiConfig
from .prompts import generation_prompt
from .refinement import refine
from .validation import validate_request


def generate_gemini(
    theme: str,
    topic: str | None = None,
    subtopic: str | None = None,
    prefix: str = "",
    lines: int = 4,
    keywords: list[str] | None = None,
    *,
    strict: bool | None = None,
    config: GeminiConfig | None = None,
) -> dict:
    prefix_words = validate_request(lines, prefix)
    parent, sub = route(theme, topic, subtopic)
    words = list(keywords or []) or default_keywords(sub)
    plan = content_plan(theme, parent, sub, words, lines)
    config = config or GeminiConfig.from_env()
    if strict is not None:
        config = replace(config, strict=strict)
    client = GeminiClient(config)
    prompt = generation_prompt(theme, parent, sub, words, plan, prefix, lines)
    token_limit = min(1400, 180 + lines * 55)
    result = refine(client.request, prompt, lines, prefix_words, token_limit, config, client.request_fallback)
    candidate = result.candidate
    warnings = [] if candidate.passed else [
        "Bài thơ do AI tạo chưa đạt đầy đủ bộ kiểm tra luật lục bát tự động hoặc tiền tố."
    ]
    return {
        "text": candidate.text, "lines": candidate.lines, "theme": theme,
        "topic": parent, "subtopic": sub, "keywords": words, "plan": plan,
        "candidates": result.candidate_count, "score": None, "components": {},
        "warnings": warnings, "quality_profile": "not_applicable",
        "form": candidate.form, "backend": "ai_poetry",
        "validation": {
            "passed": candidate.passed, "strict": config.strict,
            "violations": [asdict(v) for v in candidate.violations],
            "initial_passed": result.initial_passed,
            "repair_count": result.repair_count,
            "selected_candidate": result.selected_index,
            "penalty": candidate.penalty,
        },
        "gemini": {
            "model": config.model,
            "models_used": client.models_used,
            "selected_model": client.successful_models[result.selected_index - 1],
            "http_attempts": client.http_attempts,
        },
    }
