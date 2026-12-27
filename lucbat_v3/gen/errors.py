"""Public exceptions; callers may continue to catch RuntimeError."""


class GeminiAPIError(RuntimeError):
    def __init__(self, message: str, *, retryable: bool = False, status: int | None = None):
        super().__init__(message)
        self.retryable = retryable
        self.status = status


class GenerationDeadlineExceeded(GeminiAPIError):
    pass


class PoemValidationError(RuntimeError):
    """Generation exhausted without obtaining a valid poem."""

    def __init__(self, candidate_count: int, violations: tuple):
        super().__init__(
            f"Không sinh được bài thơ đúng thi luật sau {candidate_count} ứng viên. "
            "Hãy thử lại hoặc điều chỉnh thi ý/tiền tố."
        )
        self.candidate_count = candidate_count
        self.violations = violations
