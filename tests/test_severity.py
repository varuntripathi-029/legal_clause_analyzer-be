from app.severity import calibrate_clause, summary_counts


def _result(basis, risk, is_violation, laws=None, articles=None):
    return {
        "severity_basis": basis,
        "risk_level": risk,
        "potential_violation": {"is_violation": is_violation, "articles": articles or []},
        "applicable_laws": {
            "constitutional_articles": [],
            "statutory_provisions": laws or [],
            "labour_laws": [],
            "judicial_precedents": [],
        },
    }


def test_standard_clause_is_capped_at_low_and_not_a_violation():
    out = calibrate_clause(_result("standard", "High", True, laws=["Section 27, Indian Contract Act, 1872"]))
    assert out["risk_level"] == "Low"
    assert out["potential_violation"]["is_violation"] is False
    assert out["calibration_notes"]


def test_violation_without_verified_authority_is_downgraded():
    out = calibrate_clause(_result("illegal_or_void", "High", True))
    assert out["severity_basis"] == "unfair_or_negotiable"
    assert out["potential_violation"]["is_violation"] is False
    assert out["risk_level"] == "High"  # unfair may still be High


def test_illegal_with_authority_is_at_least_medium():
    out = calibrate_clause(
        _result("illegal_or_void", "Low", False, laws=["Section 27, Indian Contract Act, 1872"])
    )
    assert out["potential_violation"]["is_violation"] is True
    assert out["risk_level"] == "Medium"


def test_unfair_clause_clears_violation_articles():
    out = calibrate_clause(_result("unfair_or_negotiable", "Medium", True, articles=["Article 14, Constitution of India"]))
    assert out["potential_violation"] == {"is_violation": False, "articles": []}
    assert out["risk_level"] == "Medium"
    assert out["calibration_notes"] == []


def test_missing_basis_is_inferred():
    result = _result(None, "Medium", False)
    out = calibrate_clause(result)
    assert out["severity_basis"] == "unfair_or_negotiable"


def test_bad_risk_value_normalized():
    out = calibrate_clause(_result("standard", "high", False))
    assert out["risk_level"] == "Low"


def test_summary_counts():
    analyses = [
        calibrate_clause(_result("illegal_or_void", "High", True, laws=["Section 27, Indian Contract Act, 1872"])),
        calibrate_clause(_result("unfair_or_negotiable", "Medium", False)),
        calibrate_clause(_result("standard", "Low", False)),
    ]
    assert summary_counts(analyses) == {
        "critical_violations": 1,
        "moderate_concerns": 1,
        "unenforceable_clauses": ["Clause 1"],
        "failed_clauses": [],
    }


def test_failed_clauses_are_left_alone_and_excluded():
    failed = {"analysis_failed": True, "risk_level": "None", "severity_basis": "unfair_or_negotiable",
              "potential_violation": {"is_violation": False, "articles": []}}
    assert calibrate_clause(dict(failed)) == failed
    ok = calibrate_clause(_result("unfair_or_negotiable", "Medium", False))
    counts = summary_counts([ok, failed])
    assert counts["moderate_concerns"] == 1
    assert counts["failed_clauses"] == ["Clause 2"]
