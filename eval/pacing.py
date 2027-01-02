"""
Wraps a chat model for eval runs. Counts calls and tokens, paces requests
under per-minute limits, and retries 429s and transient errors. Time spent
waiting or in failed attempts is kept in `waited`, so callers can subtract it
from measured latency.
"""

import re
import time
from collections import deque
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.outputs import ChatGeneration, ChatResult

# Groq free plan limits for openai/gpt-oss-120b (console.groq.com/docs/rate-limits).
FREE_RPM = 10
FREE_TPM = 8000
FREE_RPD = 100
WINDOW_S = 60.0
MAX_WAIT_S = 120.0
MAX_ATTEMPTS = 6


class StopRun(Exception):
    """The run cannot continue now. Finished items are kept for resuming."""


def parse_duration(text):
    """Seconds in a Groq duration such as '1h2m3.5s' or '250ms'."""
    units = {"ms": 0.001, "h": 3600, "m": 60, "s": 1}
    parts = re.findall(r"(\d+(?:\.\d+)?)(ms|h|m|s)", text or "")
    return sum(float(v) * units[u] for v, u in parts) if parts else None


def _status(e):
    return getattr(e, "status_code", None) or getattr(getattr(e, "response", None), "status_code", None)


def is_rate_limit(e):
    status = _status(e)
    if status is not None:
        return status == 429
    text = str(e).lower()
    return type(e).__name__ == "RateLimitError" or "rate_limit" in text or "rate limit" in text


def is_transient(e):
    status = _status(e)
    if status is not None:
        return status == 408 or status >= 500
    return type(e).__name__ in ("APIConnectionError", "APITimeoutError")


def retry_after(e):
    headers = getattr(getattr(e, "response", None), "headers", None) or {}
    try:
        return float(headers.get("retry-after"))
    except (TypeError, ValueError):
        pass
    m = re.search(r"try again in\s+([\d.hms]+)", str(e))
    return parse_duration(m.group(1)) if m else None


class Pacer:
    """Paces requests as Groq refills its allowance and limits tokens over a sliding minute. None disables a limit."""

    def __init__(self, rpm=None, tpm=None, clock=time.monotonic, sleep=time.sleep):
        self.rpm, self.tpm = rpm, tpm
        self.clock, self.sleep = clock, sleep
        self.recent = deque()
        self.request_budget = float(rpm) if rpm else 0.0
        self.bucket_at = None
        self.expected_output = 300
        self.waited = 0.0
        self.calls = self.input_tokens = self.output_tokens = self.retries = 0
        self.truncated = False
        self.error = None

    def reset_item(self):
        self.calls = self.input_tokens = self.output_tokens = self.retries = 0
        self.truncated = False
        self.error = None

    def wait(self, seconds):
        if seconds <= 0:
            return
        start = self.clock()
        self.sleep(seconds)
        self.waited += self.clock() - start

    def acquire(self, estimate):
        # Groq refills the request allowance continuously, one request every
        # 60 / rpm seconds, rather than freeing a whole batch after a minute.
        while True:
            now = self.clock()
            while self.recent and now - self.recent[0][0] >= WINDOW_S:
                self.recent.popleft()
            over_tpm = bool(self.tpm and self.recent and sum(t for _, t in self.recent) + estimate > self.tpm)
            rpm_wait = 0.0
            if self.rpm:
                if self.bucket_at is not None:
                    elapsed = max(0.0, now - self.bucket_at)
                    self.request_budget = min(float(self.rpm), self.request_budget + elapsed * self.rpm / WINDOW_S)
                self.bucket_at = now
                if self.request_budget < 1.0 - 1e-9:
                    rpm_wait = (1.0 - self.request_budget) * WINDOW_S / self.rpm
            if not over_tpm and rpm_wait <= 0:
                if self.rpm:
                    self.request_budget = max(0.0, self.request_budget - 1.0)
                return
            tpm_wait = WINDOW_S - (now - self.recent[0][0]) + 0.01 if over_tpm else 0.0
            self.wait(max(rpm_wait, tpm_wait))

    def call(self, fn, prompt_chars):
        estimate = prompt_chars // 4 + self.expected_output
        for attempt in range(MAX_ATTEMPTS):
            self.acquire(estimate)
            start = self.clock()
            try:
                message = fn()
            except Exception as e:
                if self.rpm:
                    self.request_budget = min(float(self.rpm), self.request_budget + 1.0)
                limited = is_rate_limit(e)
                if not (limited or is_transient(e)):
                    self.error = e
                    raise
                self.waited += self.clock() - start
                delay = retry_after(e) if limited else None
                delay = min(5.0 * 2 ** attempt, 60.0) if delay is None else delay
                daily = limited and ("per day" in str(e).lower() or "(rpd)" in str(e).lower() or "(tpd)" in str(e).lower())
                if daily or delay > MAX_WAIT_S or attempt == MAX_ATTEMPTS - 1:
                    self.error = StopRun(str(e)[:300])
                    raise self.error from e
                self.retries += 1
                print(f"       {'rate limited' if limited else 'transient error'}, waiting {delay + 1:.0f}s", flush=True)
                self.wait(delay + 1)
                continue
            usage = getattr(message, "usage_metadata", None) or {}
            inp, out = usage.get("input_tokens", 0), usage.get("output_tokens", 0)
            self.recent.append((start, (inp + out) or estimate))
            if out:
                self.expected_output = max(out, 100)
            self.calls += 1
            self.input_tokens += inp
            self.output_tokens += out
            self.truncated = self.truncated or message.response_metadata.get("finish_reason") == "length"
            return message


class PacedChat(BaseChatModel):
    inner: Any = None
    pacer: Any = None
    max_tokens: Any = None

    @property
    def _llm_type(self) -> str:
        return "paced"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        if self.max_tokens:
            kwargs["max_tokens"] = self.max_tokens
        chars = sum(len(str(m.content)) for m in messages)
        message = self.pacer.call(lambda: self.inner.invoke(messages, stop=stop, **kwargs), chars)
        return ChatResult(generations=[ChatGeneration(message=message)])
