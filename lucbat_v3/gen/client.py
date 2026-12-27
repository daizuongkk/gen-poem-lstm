"""Gemini REST transport with typed failures, retry and explicit fallback."""
from __future__ import annotations

from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import http.client
import json
import math
import time
import urllib.error
import urllib.parse
import urllib.request

from .config import API_ROOT, GeminiConfig
from .errors import GeminiAPIError, GenerationDeadlineExceeded
from .prompts import INSTRUCTIONS

TRANSIENT_HTTP_STATUSES = {429, 500, 502, 503, 504}


def _retry_delay(header: str, attempt: int, cap: int) -> float:
    try:
        delay = float(header)
        if not math.isfinite(delay):
            raise ValueError
    except ValueError:
        try:
            date = parsedate_to_datetime(header)
            if date.tzinfo is None:
                date = date.replace(tzinfo=timezone.utc)
            delay = (date - datetime.now(timezone.utc)).total_seconds()
        except (ValueError, TypeError, OverflowError):
            delay = 2.0 ** attempt
    return min(float(cap), max(0.0, delay))


def _extract_text(data: object) -> str:
    if not isinstance(data, dict):
        raise GeminiAPIError("Gemini API trả về JSON không đúng cấu trúc.")
    feedback = data.get("promptFeedback") or {}
    if isinstance(feedback, dict) and feedback.get("blockReason"):
        raise GeminiAPIError("Gemini API từ chối yêu cầu sáng tác.")
    candidates = data.get("candidates") or []
    if not isinstance(candidates, list) or not candidates or not isinstance(candidates[0], dict):
        raise GeminiAPIError("Gemini API không trả về ứng viên.", retryable=True)
    candidate = candidates[0]
    reason = candidate.get("finishReason")
    if reason == "MAX_TOKENS":
        raise GeminiAPIError("Gemini API kết thúc vì hết ngân sách token.", retryable=True)
    if reason != "STOP":
        raise GeminiAPIError("Gemini API không kết thúc sinh nội dung bình thường.")
    content = candidate.get("content") or {}
    parts = content.get("parts", []) if isinstance(content, dict) else []
    if not isinstance(parts, list):
        raise GeminiAPIError("Gemini API trả về parts không hợp lệ.")
    chunks = [
        part["text"] for part in parts
        if isinstance(part, dict) and isinstance(part.get("text"), str) and not part.get("thought")
    ]
    text = "".join(chunks).strip()
    if not text:
        raise GeminiAPIError("Gemini API không trả về nội dung thơ.", retryable=True)
    return text


class GeminiClient:
    def __init__(self, config: GeminiConfig):
        self.config = config
        self.deadline = time.monotonic() + config.total_timeout_seconds
        self.http_attempts = 0
        self.models_used: list[str] = []
        self.last_model: str | None = None
        self.successful_models: list[str] = []

    def _remaining(self) -> float:
        remaining = self.deadline - time.monotonic()
        if remaining <= 0:
            raise GenerationDeadlineExceeded("Đã hết ngân sách thời gian sinh thơ.")
        return remaining

    def _sleep(self, delay: float) -> None:
        if delay >= self._remaining():
            raise GenerationDeadlineExceeded("Không đủ thời gian để thử lại Gemini API.")
        time.sleep(delay)

    def _request_model(self, prompt: str, max_output_tokens: int, model: str) -> str:
        generation_config = {"maxOutputTokens": max_output_tokens}
        # Preserve the model-specific setting supplied by the user.
        if model == "gemini-3.8-flash":
            generation_config["thinkingConfig"] = {"thinkingLevel": "LOW"}
        payload = {
            "systemInstruction": {"parts": [{"text": INSTRUCTIONS}]},
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": generation_config,
        }
        request = urllib.request.Request(
            API_ROOT + urllib.parse.quote(model, safe="") + ":generateContent",
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={"x-goog-api-key": self.config.api_key, "Content-Type": "application/json"},
            method="POST",
        )
        for attempt in range(self.config.max_attempts):
            timeout = min(self.config.request_timeout_seconds, self._remaining())
            self.http_attempts += 1
            if model not in self.models_used:
                self.models_used.append(model)
            retry_after = ""
            try:
                with urllib.request.urlopen(request, timeout=timeout) as response:
                    raw = response.read()
                self._remaining()
                try:
                    data = json.loads(raw)
                except (ValueError, UnicodeError):
                    raise GeminiAPIError("Gemini API trả về JSON không hợp lệ.", retryable=True) from None
                text = _extract_text(data)
                self.last_model = model
                self.successful_models.append(model)
                return text
            except urllib.error.HTTPError as exc:
                # Do not return raw provider messages, which may contain sensitive data.
                retry_after = exc.headers.get("Retry-After", "") if exc.headers else ""
                exc.close()
                error = GeminiAPIError(
                    f"Gemini API trả lỗi HTTP {exc.code}.",
                    retryable=exc.code in TRANSIENT_HTTP_STATUSES, status=exc.code,
                )
            except (TimeoutError, urllib.error.URLError, ConnectionError, http.client.HTTPException):
                # HTTPError is caught above; network and socket failures can be transient.
                error = GeminiAPIError("Kết nối Gemini API lỗi hoặc hết thời gian chờ.", retryable=True)
            except GenerationDeadlineExceeded:
                raise
            except GeminiAPIError as exc:
                error = exc
            if not error.retryable or attempt + 1 == self.config.max_attempts:
                raise error from None
            self._sleep(_retry_delay(retry_after, attempt, self.config.max_retry_delay_seconds))
        raise AssertionError("Unreachable: max_attempts must be positive")

    def request_fallback(self, prompt: str, max_output_tokens: int) -> str:
        """Explicit opt-in quality fallback: no automatic return to the primary."""
        if not self.config.api_key:
            raise GeminiAPIError("Chưa cấu hình GEMINI_API_KEY trong .env.")
        if not self.config.fallback_model or self.config.fallback_model == self.config.model:
            raise ValueError("Cần cấu hình một model dự phòng khác model chính.")
        return self._request_model(prompt, max_output_tokens, self.config.fallback_model)

    def request(self, prompt: str, max_output_tokens: int) -> str:
        if not self.config.api_key:
            raise GeminiAPIError("Chưa cấu hình GEMINI_API_KEY trong .env.")
        primary, fallback = self.config.model, self.config.fallback_model
        try:
            return self._request_model(prompt, max_output_tokens, primary)
        except GenerationDeadlineExceeded:
            raise
        except GeminiAPIError as primary_error:
            if not primary_error.retryable or not fallback or fallback == primary:
                raise
            try:
                return self._request_model(prompt, max_output_tokens, fallback)
            except GenerationDeadlineExceeded:
                raise
            except GeminiAPIError as fallback_error:
                raise GeminiAPIError(
                    f"Model chính và model dự phòng đều thất bại. {fallback_error}",
                    retryable=fallback_error.retryable, status=fallback_error.status,
                ) from None
