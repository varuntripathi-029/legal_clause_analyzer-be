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
