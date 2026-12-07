"""Severity calibration for clause analyses.

The model tended to mark almost every one-sided clause as a legal violation.
It now classifies each clause by *why* it matters (``severity_basis``) and the
rules below keep ``is_violation`` and ``risk_level`` consistent with that basis
and with the citations that survived grounding.
"""

from __future__ import annotations

ILLEGAL = "illegal_or_void"
UNFAIR = "unfair_or_negotiable"
STANDARD = "standard"
SEVERITY_BASES = (ILLEGAL, UNFAIR, STANDARD)

_RISK_ORDER = ["None", "Low", "Medium", "High"]

SEVERITY_RUBRIC = (
    "SEVERITY CALIBRATION (CRITICAL):\n"
    "First decide severity_basis, then risk_level. Most clauses in a real contract are NOT illegal.\n"
    f"- '{ILLEGAL}': a retrieved statute or judgment makes the clause void, unenforceable or unlawful "
    "(e.g. a post-employment non-compete under Section 27). Only this basis may set "
    "potential_violation.is_violation = true, and it requires at least one cited authority.\n"
    f"- '{UNFAIR}': lawful, but one-sided, unusually broad, or missing protections the signer "
    "should negotiate (e.g. termination without notice for one party only, IP claims over work done "
    "in personal time, binding the signer to a document they have not seen).\n"
    f"- '{STANDARD}': customary terms found in most agreements of this type and reasonable as written "
    "(e.g. following company policies, confidentiality of company information, disclosing work "
    "created for the company, returning company property, Indian governing law).\n"
    "RISK LEVEL by basis:\n"
    f"- {STANDARD} -> 'Low' (or 'None' for purely informational text).\n"
    f"- {UNFAIR} -> 'Medium' normally; 'High' only if it can cause serious, hard-to-reverse harm "
    "to the signer (e.g. loss of rights in pre-existing work, uncapped personal liability).\n"
    f"- {ILLEGAL} -> 'High' (or 'Medium' if the void part is easily severable).\n"
    "Other rules:\n"
    "- Judge the clause as written for this document type (an internship letter is not a "
    "permanent employment contract).\n"
    "- If the text is a preamble, heading block or summary that only previews a term covered in "
    "detail by a later clause, rate only its own incremental effect (usually 'Low') and point to "
    "the later clause in cross_clause_notes instead of repeating that clause's analysis.\n"
    "- An obligation to disclose or report information to the company is not a restraint of trade.\n\n"
)


def _cap(risk: str, maximum: str) -> str:
    return risk if _RISK_ORDER.index(risk) <= _RISK_ORDER.index(maximum) else maximum


def _floor(risk: str, minimum: str) -> str:
    return risk if _RISK_ORDER.index(risk) >= _RISK_ORDER.index(minimum) else minimum


def _normalize_risk(value) -> str:
    text = str(value or "").strip().capitalize()
    return text if text in _RISK_ORDER else "Medium"


def _has_verified_authority(result: dict) -> bool:
    laws = result.get("applicable_laws") or {}
    if any(laws.get(k) for k in ("constitutional_articles", "statutory_provisions", "labour_laws", "judicial_precedents")):
        return True
    return bool((result.get("potential_violation") or {}).get("articles"))


def calibrate_clause(result: dict) -> dict:
    """Make severity_basis, is_violation and risk_level agree. Run after citation grounding."""
    if result.get("analysis_failed"):
        return result
    notes: list[str] = []
    violation = result.get("potential_violation") or {"is_violation": False, "articles": []}
    risk = _normalize_risk(result.get("risk_level"))

    basis = str(result.get("severity_basis") or "").strip().lower()
    if basis not in SEVERITY_BASES:
        basis = ILLEGAL if violation.get("is_violation") else UNFAIR
        notes.append(f"severity_basis missing or invalid; inferred '{basis}'.")

    if basis == ILLEGAL and not _has_verified_authority(result):
        basis = UNFAIR
        notes.append("Downgraded from illegal_or_void: no verified authority supports a violation.")

    if basis == STANDARD:
        new_risk = _cap(risk, "Low")
    elif basis == UNFAIR:
        new_risk = _floor(risk, "Low")
    else:
        new_risk = _floor(risk, "Medium")
    if new_risk != risk:
        notes.append(f"risk_level adjusted from {risk} to {new_risk} to match severity_basis '{basis}'.")

    violation["is_violation"] = basis == ILLEGAL
    if not violation["is_violation"]:
        violation["articles"] = []
    result["potential_violation"] = violation
    result["severity_basis"] = basis
    result["risk_level"] = new_risk
    result["calibration_notes"] = notes
    return result


def summary_counts(clause_analyses: list[dict]) -> dict:
    """Counts for the executive summary, derived from the calibrated clause results."""
    failed = [i for i, a in enumerate(clause_analyses) if a.get("analysis_failed")]
    clause_analyses = [{} if a.get("analysis_failed") else a for a in clause_analyses]
    violations = [i for i, a in enumerate(clause_analyses) if (a.get("potential_violation") or {}).get("is_violation")]
    concerns = [
        i for i, a in enumerate(clause_analyses)
        if a.get("severity_basis") == UNFAIR and a.get("risk_level") in ("Medium", "High")
    ]
    return {
        "critical_violations": len(violations),
        "moderate_concerns": len(concerns),
        "unenforceable_clauses": [f"Clause {i + 1}" for i in violations],
        "failed_clauses": [f"Clause {i + 1}" for i in failed],
    }
