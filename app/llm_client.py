"""Rate-limit-aware wrapper around the Groq chat completions API.

Groq's free tier allows ~8k tokens per minute for gpt-oss-120b, and a clause
analysis uses several thousand. Firing requests blindly produced long chains
of 429 responses and, once the SDK's two retries ran out, dropped clauses.

This client:
- keeps a sliding 60-second token budget and waits before sending a request
  that would exceed it, so concurrent callers queue instead of failing;
- retries 429s itself, honouring the wait time Groq reports, and gives up at
  once on the daily (tokens-per-day) limit, where retrying cannot help;
- caches non-streaming completions by request, so re-analysing the same
  document does not spend quota again.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import re
import time
from collections import OrderedDict, deque

from groq import AsyncGroq, RateLimitError

logger = logging.getLogger(__name__)

_CHARS_PER_TOKEN = 3.5
_DEFAULT_COMPLETION_ESTIMATE = 1500
_WINDOW_SECONDS = 60.0


class DailyLimitExceeded(RuntimeError):
    """Raised when the provider's daily token quota is exhausted."""


def estimate_tokens(messages: list[dict], completion_estimate: int = _DEFAULT_COMPLETION_ESTIMATE) -> int:
    chars = sum(len(m.get("content") or "") for m in messages)
    return int(chars / _CHARS_PER_TOKEN) + completion_estimate


def parse_retry_after(message: str, headers: dict | None = None) -> float | None:
    """Seconds to wait, from a Retry-After header or Groq's 'try again in 1m2.5s' text."""
    if headers:
        value = headers.get("retry-after")
        if value:
            try:
                return float(value)
            except ValueError:
                pass
    match = re.search(r"try again in\s+((?:\d+(?:\.\d+)?(?:ms|h|m|s))+)", message or "")
    if not match:
        return None
    total = 0.0
    for amount, unit in re.findall(r"(\d+(?:\.\d+)?)(ms|h|m|s)", match.group(1)):
        amount = float(amount)
        total += {"ms": amount / 1000, "s": amount, "m": amount * 60, "h": amount * 3600}[unit]
    return total


class TokenBudget:
    """Sliding-window token budget shared by all requests in this process."""

    def __init__(self, tokens_per_minute: int, clock=time.monotonic, sleep=asyncio.sleep):
        self.limit = tokens_per_minute
        self._events: deque[list] = deque()  # [timestamp, tokens]
        self._blocked_until = 0.0
        self._lock = asyncio.Lock()
        self._clock = clock
        self._sleep = sleep

    def _used(self, now: float) -> int:
        while self._events and now - self._events[0][0] >= _WINDOW_SECONDS:
            self._events.popleft()
        return sum(tokens for _, tokens in self._events)

    def settle(self, entry: list | None, actual_tokens: int) -> None:
        """Replace a reservation's estimate with the tokens the call actually used."""
        if entry is not None and actual_tokens > 0:
            entry[1] = actual_tokens

    def refund(self, entry: list | None) -> None:
        """Drop a reservation for a request the provider rejected (it used no tokens)."""
        if entry is not None:
            try:
                self._events.remove(entry)
            except ValueError:
                pass

    async def acquire(self, tokens: int) -> list | None:
        """Reserve ``tokens``; returns a handle for :meth:`settle` / :meth:`refund`."""
        if self.limit <= 0 and self._clock() >= self._blocked_until:
            return None
        async with self._lock:
            while True:
                now = self._clock()
                if now < self._blocked_until:
                    await self._sleep(self._blocked_until - now)
                    continue
                used = self._used(now)
                # A request larger than the whole budget may go when the window is empty.
                if self.limit <= 0 or used + tokens <= self.limit or not self._events:
                    entry = [now, tokens]
                    self._events.append(entry)
                    return entry
                wait = _WINDOW_SECONDS - (now - self._events[0][0]) + 0.05
                # Short steps so refunds and settled (smaller) reservations are noticed quickly.
                await self._sleep(min(max(wait, 0.05), 1.0))

    def penalize(self, seconds: float) -> None:
        """After a 429, hold back every request for ``seconds``."""
        self._blocked_until = max(self._blocked_until, self._clock() + seconds)


class RateLimitedLLM:
    def __init__(
        self,
        api_key: str,
        tokens_per_minute: int = 8000,
        max_retries: int = 6,
        cache_size: int = 256,
        client: AsyncGroq | None = None,
        sleep=asyncio.sleep,
    ):
        self.client = client or AsyncGroq(api_key=api_key, max_retries=0)
        self.budget = TokenBudget(tokens_per_minute, sleep=sleep)
        self.max_retries = max_retries
        self.cache_size = cache_size
        self._cache: OrderedDict[str, str] = OrderedDict()
        self._daily_exhausted_until = 0.0
        self._clock = time.monotonic
        self._sleep = sleep
        self.stats = {"calls": 0, "cache_hits": 0, "rate_limited": 0, "prompt_tokens": 0, "completion_tokens": 0}

    @staticmethod
    def _cache_key(kwargs: dict) -> str:
        return hashlib.sha256(json.dumps(kwargs, sort_keys=True, default=str).encode()).hexdigest()

    async def complete(self, *, use_cache: bool = True, completion_estimate: int = _DEFAULT_COMPLETION_ESTIMATE, **kwargs) -> str:
        """Run a non-streaming chat completion and return the message content."""
        key = self._cache_key(kwargs) if use_cache and self.cache_size > 0 else None
        if key and key in self._cache:
            self._cache.move_to_end(key)
            self.stats["cache_hits"] += 1
            return self._cache[key]

        response = await self._with_retries(kwargs, completion_estimate)
        content = response.choices[0].message.content or ""
        usage = getattr(response, "usage", None)
        if usage is not None:
            self.stats["prompt_tokens"] += getattr(usage, "prompt_tokens", 0) or 0
            self.stats["completion_tokens"] += getattr(usage, "completion_tokens", 0) or 0
            logger.info(
                "LLM call: prompt=%s completion=%s tokens",
                getattr(usage, "prompt_tokens", "?"),
                getattr(usage, "completion_tokens", "?"),
            )

        if key:
            self._cache[key] = content
            if len(self._cache) > self.cache_size:
                self._cache.popitem(last=False)
        return content

    async def stream(self, **kwargs):
        """Start a streaming chat completion (budgeted and retried, never cached)."""
        return await self._with_retries({**kwargs, "stream": True}, _DEFAULT_COMPLETION_ESTIMATE)

    async def _with_retries(self, kwargs: dict, completion_estimate: int):
        estimate = estimate_tokens(kwargs.get("messages", []), completion_estimate)
        for attempt in range(self.max_retries + 1):
            if self._clock() < self._daily_exhausted_until:
                raise DailyLimitExceeded(
                    "The language model's daily token quota is exhausted. Try again later."
                )
            entry = await self.budget.acquire(estimate)
            if self._clock() < self._daily_exhausted_until:
                self.budget.refund(entry)
                raise DailyLimitExceeded(
                    "The language model's daily token quota is exhausted. Try again later."
                )
            self.stats["calls"] += 1
            try:
                response = await self.client.chat.completions.create(**kwargs)
            except RateLimitError as exc:
                self.budget.refund(entry)
                self.stats["rate_limited"] += 1
                message = str(exc)
                if "per day" in message.lower() or "(tpd)" in message.lower():
                    retry = parse_retry_after(message) or 600.0
                    self._daily_exhausted_until = self._clock() + retry
                    logger.error("Daily token quota exhausted; failing LLM calls for %.0fs", retry)
                    raise DailyLimitExceeded(
                        "The language model's daily token quota is exhausted. Try again later."
                    ) from exc
                if attempt == self.max_retries:
                    raise
                headers = dict(getattr(getattr(exc, "response", None), "headers", {}) or {})
                wait = parse_retry_after(message, headers) or min(2 ** attempt, 30)
                wait = min(wait, 120) + 0.25
                logger.warning("Rate limited (attempt %d/%d); waiting %.1fs", attempt + 1, self.max_retries, wait)
                self.budget.penalize(wait)
                continue
            except Exception:
                self.budget.refund(entry)
                raise
            usage = getattr(response, "usage", None)
            if usage is not None:
                self.budget.settle(entry, getattr(usage, "total_tokens", 0) or 0)
            return response
        raise RuntimeError("unreachable")
