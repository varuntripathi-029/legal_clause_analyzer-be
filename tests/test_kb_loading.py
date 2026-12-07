import json
from pathlib import Path

from app.rag_core import LegalRAGPipeline

DATA = Path(__file__).resolve().parent.parent / "data"


def _load(name):
    return json.loads((DATA / name).read_text(encoding="utf-8"))


def test_every_case_is_indexed():
    cases = _load("cases.json")
    docs = [LegalRAGPipeline.normalize_kb_document(c) for c in cases]
    assert all(docs), "a case entry was dropped during normalization"
    for raw, doc in zip(cases, docs):
        assert doc["metadata"]["type"] == "judgment"
        assert raw["case_name"] in doc["text"]
        assert doc["title"].startswith(raw["case_name"])


def test_statutes_get_titles():
    for raw in _load("legal_kb.json"):
        doc = LegalRAGPipeline.normalize_kb_document(raw)
        assert doc is not None
        assert doc["title"] != "Unknown source"
        assert raw["metadata"]["reference"] in doc["title"]
        # The Act name must be part of what gets embedded.
        assert raw["metadata"]["source"] in doc["embed_text"]


def test_empty_entries_are_skipped():
    assert LegalRAGPipeline.normalize_kb_document({"text": "  ", "metadata": {}}) is None


def test_sources_are_numbered_with_labels():
    docs = [
        LegalRAGPipeline.normalize_kb_document(r)
        for r in (_load("legal_kb.json")[16], _load("cases.json")[12])
    ]
    rendered = LegalRAGPipeline.format_sources(docs)
    assert "[S1] Section 27, Indian Contract Act, 1872" in rendered
    assert "[S2] Niranjan Shankar Golikari v. Century Spinning (AIR 1967 SC 1098)" in rendered
    assert "Unknown" not in rendered


def test_unverified_citations_hidden_from_model_schema_but_accepted():
    from app.schemas import ClauseAnalysis

    assert "unverified_citations" in ClauseAnalysis.model_fields
    assert ClauseAnalysis.model_fields["unverified_citations"].is_required() is False
