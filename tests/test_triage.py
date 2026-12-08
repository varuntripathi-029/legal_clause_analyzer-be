import asyncio
import json

from app.rag_core import LegalRAGPipeline
from app.schemas import ClauseAnalysis
from app.triage import force_review, parse_triage, quick_check_analysis

CLAUSES = [
    "Roles. You shall perform duties as assigned by the Company.",
    "Termination. The Company may terminate the internship at any time without notice.",
    "Return of property. You shall return all Company property.",
]


def test_force_review_patterns():
    assert force_review(CLAUSES[1])
    assert force_review("You agree to indemnify the Company")
    assert force_review("You waive any moral rights")
    assert not force_review(CLAUSES[0])


def test_parse_triage_overrides_and_fills_missing():
    content = json.dumps({
        "contract_summary": "An internship letter.",
        "clauses": [
            {"clause_number": 1, "label": "standard", "summary": "Duties", "reason": "Customary", "certainty": 90},
            {"clause_number": 2, "label": "standard", "summary": "Termination", "reason": "?", "certainty": 80},
            {"clause_number": 99, "label": "standard"},
        ],
    })
    summary, labels = parse_triage(content, CLAUSES)
    assert summary == "An internship letter."
    assert labels[0]["label"] == "standard"
    assert labels[1]["label"] == "review" and labels[1]["forced_review"]  # keyword override
    assert labels[2]["label"] == "review"  # missing from response


def test_quick_check_result_matches_schema():
    result = quick_check_analysis({"summary": "Duties", "reason": "Customary.", "certainty": 85})
    model = ClauseAnalysis.model_validate(result)
    assert model.risk_level == "Low" and model.severity_basis == "standard"
    assert model.analysis_depth == "quick_check"
    assert model.potential_violation.is_violation is False


def _pipeline():
    pipe = LegalRAGPipeline.__new__(LegalRAGPipeline)
    pipe.concurrency = 2
    pipe.batch_size = 2
    return pipe


def test_analyze_contract_streams_quick_checks_first_then_batches():
    pipe = _pipeline()
    clauses = ["a", "b", "c", "d", "e"]
    batches_seen = []

    async def triage(text, cl):
        return "summary", {
            0: {"label": "standard", "summary": "A", "reason": "ok", "certainty": 90},
            1: {"label": "review"}, 2: {"label": "review"},
            3: {"label": "standard", "summary": "D", "reason": "ok", "certainty": 90},
            4: {"label": "review"},
        }

    async def batch(indices, cl, summary):
        batches_seen.append(list(indices))
        return {i: {"clause_summary": cl[i], "analysis_depth": "full"} for i in indices}

    async def executive(contract_summary, clause_analyses, all_clauses):
        return {"n": len(clause_analyses)}

    pipe.triage_contract, pipe.analyze_clause_batch, pipe.generate_executive_summary = triage, batch, executive

    async def collect():
        return [e async for e in pipe.analyze_contract(clauses, "text")]

    events = asyncio.run(collect())
    assert events[0] == {"type": "summary", "text": "summary"}
    clause_events = [e for e in events if e["type"] == "clause"]
    assert [e["index"] for e in clause_events[:2]] == [0, 3]  # quick checks first
    assert sorted(e["index"] for e in clause_events) == [0, 1, 2, 3, 4]
    assert sorted(batches_seen) == [[1, 2], [4]]
    assert events[-1] == {"type": "executive_summary", "summary": {"n": 5}}


def test_batch_falls_back_to_single_analysis_for_omitted_clauses():
    pipe = _pipeline()
    pipe.model_name = "openai/gpt-oss-120b"
    pipe.reasoning_effort = "low"
    pipe.grounder = type("G", (), {"ground_clause_analysis": staticmethod(lambda r: r)})()

    async def retrieve(text, top_k=5):
        return [{"title": f"Source for {text}", "text": "..."}], 0.4

    class LLM:
        last_kwargs = None

        async def complete(self, **kwargs):
            LLM.last_kwargs = kwargs
            return json.dumps({"analyses": [{
                "clause_number": 1, "clause_summary": "first", "severity_basis": "standard", "risk_level": "Low",
                "potential_violation": {"is_violation": False, "articles": []}, "applicable_laws": {},
                "llm_certainty": 80,
            }]})

    singles = []

    async def single(clause_text, clause_index, **kwargs):
        singles.append(clause_index)
        return {"clause_summary": "single"}

    pipe.smart_retrieve, pipe.llm, pipe.analyze_clause = retrieve, LLM(), single
    results = asyncio.run(pipe.analyze_clause_batch([0, 1], ["x", "y"], "summary"))
    assert results[0]["clause_summary"] == "first" and results[0]["analysis_depth"] == "full"
    assert results[1] == {"clause_summary": "single"}
    assert singles == [1]
    assert LLM.last_kwargs["reasoning_effort"] == "low"
    prompt = LLM.last_kwargs["messages"][1]["content"]
    assert "[S1] Source for x" in prompt and "[S2] Source for y" in prompt
