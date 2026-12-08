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


def test_budget_waits_for_refill():
    clock = FakeClock()
    budget = TokenBudget(8000, clock=clock, sleep=clock.sleep)

    async def run():
        await budget.acquire(5000)
        await budget.acquire(5000)  # 3000 left; 2000 more refill at ~133/s

    asyncio.run(run())
    assert 14 <= clock.now < 20


def test_budget_allows_oversized_request_when_empty():
    clock = FakeClock()
    budget = TokenBudget(1000, clock=clock, sleep=clock.sleep)
    asyncio.run(budget.acquire(5000))
    assert clock.now == 0


def test_retries_after_rate_limit_then_succeeds():
    clock = FakeClock()
    llm, completions = _llm(
        [_rate_limit("Rate limit reached on tokens per minute (TPM). Please try again in 2s."), _response('{"ok": true}')],
        clock,
    )
    content = asyncio.run(llm.complete(model="m", messages=MESSAGES))
    assert content == '{"ok": true}'
    assert completions.calls == 2
    assert clock.now >= 2
    assert llm.stats["rate_limited"] == 1


def test_daily_limit_fails_fast():
    clock = FakeClock()
    llm, completions = _llm(
        [_rate_limit("Rate limit reached on tokens per day (TPD): Limit 200000. Please try again in 30m.")],
        clock,
    )
    with pytest.raises(DailyLimitExceeded):
        asyncio.run(llm.complete(model="m", messages=MESSAGES))
    assert completions.calls == 1
    assert clock.now < 1


def test_gives_up_after_max_retries():
    clock = FakeClock()
    errors = [_rate_limit("tokens per minute. Please try again in 1s.") for _ in range(3)]
    llm, completions = _llm(errors, clock, max_retries=2)
    with pytest.raises(RateLimitError):
        asyncio.run(llm.complete(model="m", messages=MESSAGES))
    assert completions.calls == 3


def test_cache_avoids_second_call():
    clock = FakeClock()
    llm, completions = _llm([_response("a")], clock)

    async def run():
        first = await llm.complete(model="m", messages=MESSAGES, temperature=0.1)
        second = await llm.complete(model="m", messages=MESSAGES, temperature=0.1)
        return first, second

    assert asyncio.run(run()) == ("a", "a")
    assert completions.calls == 1
    assert llm.stats["cache_hits"] == 1


def test_cache_can_be_bypassed():
    clock = FakeClock()
    llm, completions = _llm([_response("a"), _response("b")], clock)

    async def run():
        await llm.complete(model="m", messages=MESSAGES)
        return await llm.complete(model="m", messages=MESSAGES, use_cache=False)

    assert asyncio.run(run()) == "b"
    assert completions.calls == 2


def test_concurrent_clause_analysis_yields_all_and_contains_failures():
    from app.rag_core import LegalRAGPipeline

    pipe = LegalRAGPipeline.__new__(LegalRAGPipeline)
    pipe.concurrency = 3
    running = {"now": 0, "max": 0}

    async def fake_analyze(clause_text, clause_index, **kwargs):
        running["now"] += 1
        running["max"] = max(running["max"], running["now"])
        await asyncio.sleep(0.01 * (5 - clause_index))
        running["now"] -= 1
        if clause_index == 2:
            raise ValueError("boom")
        return {"clause_summary": clause_text}

    pipe.analyze_clause = fake_analyze

    async def collect():
        return [item async for item in pipe.analyze_clauses_concurrently(["a", "b", "c", "d", "e"], "summary")]

    results = asyncio.run(collect())
    assert sorted(i for i, _ in results) == [0, 1, 2, 3, 4]
    by_index = dict(results)
    assert by_index[2]["analysis_failed"] is True
    assert by_index[4] == {"clause_summary": "e"}
    assert running["max"] <= 3


def test_rejected_request_is_refunded_from_budget():
    clock = FakeClock()
    llm, _ = _llm([_rate_limit("tokens per minute. Please try again in 1s."), _response("ok")], clock)
    estimate = llm.estimate(MESSAGES, 1500)
    asyncio.run(llm.complete(model="m", messages=MESSAGES))
    # The rejected attempt was refunded; only the successful reservation remains.
    assert llm.budget.available == pytest.approx(8000 - estimate)


def test_budget_settles_to_actual_usage():
    clock = FakeClock()
    response = _response("ok")
    response.usage.total_tokens = 321
    llm, _ = _llm([response], clock)
    asyncio.run(llm.complete(model="m", messages=MESSAGES))
    assert llm.budget.available == pytest.approx(8000 - 321)


def test_daily_limit_latches_and_skips_further_calls():
    clock = FakeClock()
    llm, completions = _llm(
        [_rate_limit("Rate limit reached on tokens per day (TPD). Please try again in 10m0s.")], clock
    )

    async def run():
        for _ in range(3):
            with pytest.raises(DailyLimitExceeded):
                await llm.complete(model="m", messages=MESSAGES, use_cache=False)

    asyncio.run(run())
    assert completions.calls == 1
    assert clock.now < 1


def test_estimates_learn_from_actual_usage():
    clock = FakeClock()
    responses = [_response(str(i), prompt=50, completion=200) for i in range(5)]
    llm, _ = _llm(responses, clock)
    before = llm.estimate(MESSAGES, 1500)

    async def run():
        for i in range(5):
            await llm.complete(model="m", messages=MESSAGES, use_cache=False)

    asyncio.run(run())
    after = llm.estimate(MESSAGES, 1500)
    assert after < before / 2  # ~250 real tokens vs a 1,600+ initial guess


def test_budget_syncs_to_provider_headers():
    clock = FakeClock()

    class Raw:
        headers = {"x-ratelimit-remaining-tokens": "1200", "x-ratelimit-reset-tokens": "51s"}

        def parse(self):
            return _response("ok")

    class RawApi:
        async def create(self, **kwargs):
            return Raw()

    completions = SimpleNamespace(with_raw_response=RawApi())
    llm = RateLimitedLLM(api_key="t", client=SimpleNamespace(chat=SimpleNamespace(completions=completions)), sleep=clock.sleep)
    llm.budget = TokenBudget(8000, clock=clock, sleep=clock.sleep)
    llm._clock = clock
    assert asyncio.run(llm.complete(model="m", messages=MESSAGES)) == "ok"
    assert llm.budget.available == pytest.approx(1200)

