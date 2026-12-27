"""Bounded candidate generation, error-guided repair and stable best selection."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from .config import GeminiConfig
from .errors import PoemValidationError
from .prompts import repair_prompt
from .validation import PoemCandidate, evaluate


@dataclass(frozen=True)
class RefinementResult:
    candidate: PoemCandidate
    candidate_count: int
    repair_count: int
    initial_passed: bool
    selected_index: int


def refine(
    request: Callable[[str, int], str],
    prompt: str,
    lines: int,
    prefix: list[str],
    token_limit: int,
    config: GeminiConfig,
    fallback_request: Callable[[str, int], str] | None = None,
) -> RefinementResult:
    best: PoemCandidate | None = None
    best_raw = ""
    count = repairs = best_index = 0
    initial_passed = False
    for _ in range(config.generation_rounds):
        next_prompt = prompt
        # Each restart requests a fresh poem; repairs always target the global best.
        for repair_index in range(config.repair_rounds + 1):
            if repair_index:
                assert best is not None
                next_prompt = repair_prompt(prompt, best_raw, best.violations)
                repairs += 1
            raw = request(next_prompt, token_limit)
            current = evaluate(raw, lines, prefix)
            count += 1
            if count == 1:
                initial_passed = current.passed
            if current.passed:
                return RefinementResult(current, count, repairs, initial_passed, count)
            if best is None or current.rank < best.rank:
                best, best_raw, best_index = current, raw, count
            # Keep the earlier candidate on a tie; a new model call cannot
            # accidentally replace the best with a worse candidate.
    assert best is not None
    if (config.fallback_on_validation_failure and fallback_request is not None
            and config.fallback_model and config.fallback_model != config.model):
        raw = fallback_request(repair_prompt(prompt, best_raw, best.violations), token_limit)
        count += 1
        repairs += 1
        current = evaluate(raw, lines, prefix)
        if current.passed:
            return RefinementResult(current, count, repairs, initial_passed, count)
        if current.rank < best.rank:
            best, best_index = current, count
    if config.strict:
        raise PoemValidationError(count, best.violations)
    return RefinementResult(best, count, repairs, initial_passed, best_index)
