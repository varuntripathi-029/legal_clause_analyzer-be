"""Clause triage: decide which clauses need a full legal analysis.

One call on a small, fast model (with its own rate-limit quota) summarises the
contract and labels every clause as ``standard`` or ``review``. Standard
clauses get a quick-check result straight away; only ``review`` clauses go to
the large model. Keyword rules force review for clause types that are risky
often enough that a small model should not be trusted to wave them through.
"""

from __future__ import annotations

import json
import re

STANDARD = "standard"
REVIEW = "review"

# Clause types that always get a full review, whatever the triage model says.
_FORCE_REVIEW_PATTERNS = [
    r"non[- ]?compet", r"\bcompet(e|ing|itor)", r"\bbond\b", r"penalt", r"liquidated damages",
    r"indemn", r"\bwaive", r"\bwaiver", r"terminat", r"without notice", r"forfeit",
    r"\bdeduct", r"original (certificates?|documents?)", r"\bcertificates?\b", r"surety",
    r"arbitrat", r"exclusive jurisdiction", r"non[- ]?solicit", r"restrain", r"\bcovenant",
    r"assign(s|ment)? .{0,40}(all|any) (rights|inventions|intellectual)", r"overrid|prevail",
]
_FORCE_REVIEW_RE = re.compile("|".join(_FORCE_REVIEW_PATTERNS), re.IGNORECASE)

TRIAGE_SYSTEM_PROMPT = (
    "You triage clauses of an Indian employment, internship or similar agreement before a detailed legal review.\n"
    "1. Write a 3-5 sentence summary of the whole document: parties, document type, key obligations, "
    "compensation, restrictive or one-sided terms.\n"
    "2. Label EVERY clause:\n"
    "- 'standard': customary and reasonable as written (e.g. duties as assigned, following company policies, "
    "confidentiality of company information, returning company property, disclosing work done for the company, "
    "Indian governing law, informational headers).\n"
    "- 'review': anything one-sided, unusually broad, restrictive, punitive, waiving rights, imposing liability, "
    "binding the signer to unseen documents, or that you are unsure about. When in doubt, choose 'review'.\n"
    "For each clause give a one-sentence plain-English summary and a one-sentence reason for the label.\n"
    'Return ONLY JSON: {"contract_summary":"string","clauses":[{"clause_number":1,"label":"standard|review",'
    '"summary":"string","reason":"string","certainty":"integer 0-100"}]}'
)


def build_triage_prompt(contract_text: str, clauses: list[str], clause_chars: int = 400) -> str:
    listed = "\n\n".join(
        f"Clause {i + 1}: {c[:clause_chars]}{' [...]' if len(c) > clause_chars else ''}"
        for i, c in enumerate(clauses)
    )
    return f"DOCUMENT (for the summary):\n{contract_text[:6000]}\n\nCLAUSES TO LABEL:\n{listed}"


def force_review(clause: str) -> bool:
    return bool(_FORCE_REVIEW_RE.search(clause))


def parse_triage(content: str, clauses: list[str]) -> tuple[str, dict[int, dict]]:
    """Parse the triage response into (summary, {clause_index: label info}).

    Clauses missing from the response, or matching a force-review pattern, are
    labelled 'review'.
    """
    data = json.loads(content)
    summary = str(data.get("contract_summary") or "").strip()
    labels: dict[int, dict] = {}
    for item in data.get("clauses") or []:
        try:
            index = int(item.get("clause_number")) - 1
        except (TypeError, ValueError):
            continue
        if 0 <= index < len(clauses):
            labels[index] = {
                "label": STANDARD if str(item.get("label", "")).strip().lower() == STANDARD else REVIEW,
                "summary": str(item.get("summary") or "").strip(),
                "reason": str(item.get("reason") or "").strip(),
                "certainty": _int(item.get("certainty"), 60),
            }
    for index, clause in enumerate(clauses):
        info = labels.setdefault(index, {"label": REVIEW, "summary": "", "reason": "", "certainty": 0})
        if info["label"] == STANDARD and force_review(clause):
            info["label"] = REVIEW
            info["forced_review"] = True
    return summary, labels


def quick_check_analysis(info: dict) -> dict:
    """Clause result for a clause triaged as standard (no full analysis was run)."""
    certainty = max(0, min(100, info.get("certainty", 60)))
    return {
        "clause_summary": info.get("summary") or "Standard clause.",
        "potential_violation": {"is_violation": False, "articles": []},
        "applicable_laws": {
            "constitutional_articles": [],
            "statutory_provisions": [],
            "labour_laws": [],
            "judicial_precedents": [],
        },
        "legal_reasoning": (info.get("reason") or "Customary term for this type of agreement.")
        + " (Quick check: triaged as a standard clause, so no full legal analysis was run.)",
        "severity_basis": "standard",
        "risk_level": "Low",
        "llm_certainty": certainty,
        "confidence_score": certainty,
        "retrieval_confidence": {"level": "N/A", "reason": "Not retrieved: quick check only."},
        "retrieval_reasoning": [],
        "cross_clause_notes": [],
        "unverified_citations": [],
        "calibration_notes": [],
        "analysis_depth": "quick_check",
    }


def _int(value, default: int) -> int:
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return default
