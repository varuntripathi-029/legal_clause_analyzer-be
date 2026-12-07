import asyncio
from types import SimpleNamespace

import httpx
import pytest
from groq import RateLimitError

from app.llm_client import DailyLimitExceeded, RateLimitedLLM, TokenBudget, parse_retry_after


class FakeClock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now

    async def sleep(self, seconds):
        self.now += seconds


def _rate_limit(message):
    request = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
    return RateLimitError(message, response=httpx.Response(429, request=request), body=None)


def _response(content="{}", prompt=100, completion=50):
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=content))],
        usage=SimpleNamespace(prompt_tokens=prompt, completion_tokens=completion),
    )


class FakeCompletions:
    def __init__(self, outcomes):
        self.outcomes = list(outcomes)
        self.calls = 0

    async def create(self, **kwargs):
        self.calls += 1
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def _llm(outcomes, clock, **kwargs):
    completions = FakeCompletions(outcomes)
    client = SimpleNamespace(chat=SimpleNamespace(completions=completions))
    llm = RateLimitedLLM(api_key="test", client=client, sleep=clock.sleep, **kwargs)
    llm.budget = TokenBudget(kwargs.get("tokens_per_minute", 8000), clock=clock, sleep=clock.sleep)
    llm._clock = clock
    return llm, completions


MESSAGES = [{"role": "user", "content": "x" * 350}]  # ~100 tokens + completion estimate


def test_parse_retry_after():
    assert parse_retry_after("Please try again in 1m2.5s. Need more tokens?") == pytest.approx(62.5)
    assert parse_retry_after("Please try again in 112.499999ms.") == pytest.approx(0.1125, rel=1e-3)
    assert parse_retry_after("no hint") is None
    assert parse_retry_after("x", {"retry-after": "7"}) == 7.0


def test_budget_waits_for_window_to_free_up():
    clock = FakeClock()
    budget = TokenBudget(8000, clock=clock, sleep=clock.sleep)

    async def run():
        await budget.acquire(5000)
        await budget.acquire(5000)  # must wait for the first to leave the 60s window

    asyncio.run(run())
    assert clock.now >= 60


def test_budget_allows_oversized_request_when_empty():
    clock = FakeClock()
    budget = TokenBudget(1000, clock=clock, sleep=clock.sleep)
    asyncio.run(budget.acquire(5000))
    assert clock.now == 0
