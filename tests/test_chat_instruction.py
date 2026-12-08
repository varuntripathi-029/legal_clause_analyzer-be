from main import build_chat_instruction


def test_instruction_lists_clauses_without_results():
    text = build_chat_instruction(["Pay is 10k.", "No notice period."])
    assert "Clause 1: Pay is 10k." in text
    assert "Clause 2: No notice period." in text
    assert "-> Analysis" not in text


def test_instruction_includes_analysis_and_skips_failed():
    results = {
        0: {
            "risk_level": "High",
            "severity_basis": "illegal_or_void",
            "potential_violation": {"is_violation": True},
            "legal_reasoning": "Void restraint of trade.",
            "applicable_laws": {"statutory_provisions": ["Section 27, Indian Contract Act, 1872"]},
        },
        1: {"analysis_failed": True, "risk_level": "None"},
    }
    text = build_chat_instruction(["Non-compete for 2 years.", "Other."], results, "Internship letter.")
    assert "CONTRACT SUMMARY:\nInternship letter." in text
    assert "risk High, illegal_or_void, violation" in text
    assert "Section 27, Indian Contract Act, 1872" in text
    assert text.count("-> Analysis") == 1
