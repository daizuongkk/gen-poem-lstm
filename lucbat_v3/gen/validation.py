"""Detailed diagnostics using exactly the project's existing prosody primitives."""
from __future__ import annotations

from dataclasses import dataclass
import re
from lucbat_v2.poetics import BANG, form_metrics, is_syllable, required_tone, rhyme, tokenize, tone, tone_ok

# Permit ordinary punctuation and the formatting accepted by the old adapter.
_LINE_MARKER = re.compile(r"^\s*(?:[-*•]|\d+[.)、])\s*")
_PUNCTUATION = frozenset(".,!?;:…—–-()«»“”‘’\"'")
_WEIGHTS = {
    "INVALID_LINE_COUNT": 10, "INVALID_SYLLABLE_COUNT": 8,
    "INVALID_PREFIX": 8, "INVALID_RHYME": 5, "INVALID_TONE": 3,
    "INVALID_TONE_CONTRAST": 3, "INVALID_SYLLABLE": 5, "INVALID_FORMAT": 5,
    "FORM_METRICS_FAILED": 10,
}


@dataclass(frozen=True)
class FormViolation:
    code: str
    line: int
    message: str
    position: int | None = None
    related_line: int | None = None
    magnitude: int = 1


@dataclass(frozen=True)
class PoemCandidate:
    text: str
    lines: list[list[str]]
    form: dict
    violations: tuple[FormViolation, ...]

    @property
    def passed(self) -> bool:
        return self.form["strict"]["passed"] == 1 and not self.violations

    @property
    def rank(self) -> tuple[int, int, int, int]:
        # Structural completeness first, then hard prefix, then weighted prosody.
        def magnitude(code):
            return sum(v.magnitude for v in self.violations if v.code == code)
        return (magnitude("INVALID_LINE_COUNT"), magnitude("INVALID_SYLLABLE_COUNT"),
                magnitude("INVALID_PREFIX"), self.penalty)

    @property
    def penalty(self) -> int:
        return sum(_WEIGHTS[v.code] * v.magnitude for v in self.violations)


def _unexpected_characters(text: str) -> bool:
    import unicodedata
    text = unicodedata.normalize("NFC", text)
    return any(not (ch.isalpha() or ch.isspace() or ch in _PUNCTUATION) for ch in text)


def validate_request(lines: int, prefix: str) -> list[str]:
    # Same input bounds as the archived LSTM decoder.
    if type(lines) is not int or not 2 <= lines <= 16 or lines % 2:
        raise ValueError("Số dòng phải là số chẵn từ 2 đến 16.")
    words = tokenize(prefix)
    if len(words) > 5 or _unexpected_characters(prefix) or "\n" in prefix or "\r" in prefix:
        raise ValueError("Tiền tố phải có tối đa 5 tiếng, trên một dòng, không chứa chữ số/ký hiệu lạ.")
    if prefix.strip() and not words:
        raise ValueError("Tiền tố không có tiếng hợp lệ.")
    if any(not is_syllable(w) or not tone_ok(w, i) for i, w in enumerate(words, 1)):
        raise ValueError("Tiền tố không phù hợp với luật thanh của câu lục.")
    return words


def evaluate(text: str, expected: int, prefix: list[str]) -> PoemCandidate:
    parsed: list[list[str]] = []
    violations: list[FormViolation] = []

    def add(code, line, message, position=None, related_line=None, magnitude=1):
        violations.append(FormViolation(code, line, message, position, related_line, magnitude))

    for raw in text.splitlines():
        if not raw.strip():
            continue
        clean = _LINE_MARKER.sub("", raw).strip()
        words = tokenize(clean)
        number = len(parsed) + 1
        if not words or _unexpected_characters(clean):
            add("INVALID_FORMAT", number, f"Dòng {number} có ký hiệu, chữ số hoặc nội dung không hợp lệ.")
        parsed.append(words)

    if len(parsed) != expected:
        add("INVALID_LINE_COUNT", 0, f"Có {len(parsed)} dòng, yêu cầu {expected}.",
            magnitude=abs(len(parsed) - expected))
    for idx, words in enumerate(parsed[:expected]):
        n = idx + 1
        length = 6 + 2 * (idx % 2)
        if len(words) != length:
            add("INVALID_SYLLABLE_COUNT", n, f"Dòng {n} có {len(words)} tiếng, cần {length}.",
                magnitude=abs(len(words) - length))
        for j, word in enumerate(words, 1):
            if not is_syllable(word):
                add("INVALID_SYLLABLE", n, f"Dòng {n}, tiếng {j} '{word}' không hợp lệ.", j)
        # Even when length is wrong, report available positions; missing positions are
        # already covered by length diagnostics.
        for j in (2, 4, 6, 8) if idx % 2 else (2, 4, 6):
            if j <= len(words) and not tone_ok(words[j - 1], j):
                required = "bằng" if required_tone(j) == "bang" else "trắc"
                add("INVALID_TONE", n, f"Dòng {n}, tiếng {j} '{words[j-1]}' (thanh {tone(words[j-1])}) phải là thanh {required}.", j)
        if idx % 2 and len(words) >= 8:
            a, b = words[5], words[7]
            if not (tone(a) in BANG and tone(b) in BANG and tone(a) != tone(b)):
                add("INVALID_TONE_CONTRAST", n, f"Dòng {n}, tiếng 6 '{a}' và tiếng 8 '{b}' phải đối ngang–huyền.", 6)
        if idx:
            prev = parsed[idx - 1]
            pos = 6 if idx % 2 else 8
            if len(prev) >= pos and len(words) >= 6:
                a, b = prev[pos - 1], words[5]
                if not rhyme(a) or rhyme(a) != rhyme(b):
                    add("INVALID_RHYME", n - 1, f"Dòng {n-1} tiếng {pos} '{a}' (vần {rhyme(a)}) không vần với dòng {n} tiếng 6 '{b}' (vần {rhyme(b)}).", pos, n)
    if prefix and (not parsed or parsed[0][:len(prefix)] != prefix):
        add("INVALID_PREFIX", 1, f"Bài phải bắt đầu bằng '{' '.join(prefix)}'.")

    form = form_metrics(parsed, expected)
    if not violations and form["strict"]["passed"] != 1:
        # Fail closed if shared metrics change in a newer version of the project.
        add("FORM_METRICS_FAILED", 0, f"Bộ thi luật dùng chung báo lỗi: {form}.")
    return PoemCandidate("\n".join(" ".join(row) for row in parsed), parsed, form, tuple(violations))
