from app.citations import CitationGrounder, citation_label

KB = [
    {"text": "...", "metadata": {"source": "Constitution of India", "reference": "Article 19", "type": "fundamental_right"}},
    {"text": "...", "metadata": {"source": "Indian Contract Act, 1872", "reference": "Section 2", "type": "statute"}},
    {"text": "...", "metadata": {"source": "Indian Contract Act, 1872", "reference": "Section 27", "type": "statute"}},
    {"text": "...", "metadata": {"source": "Copyright Act, 1957", "reference": "Section 17", "type": "statute"}},
    {"text": "...", "metadata": {"source": "Indian Contract Act, 1872", "reference": "Section 17", "type": "statute"}},
    {"text": "...", "metadata": {"source": "Supreme Court of India", "reference": "Niranjan Shankar Golikari v. Century Spinning", "type": "judgment", "year": 1967}},
]


def grounder():
    return CitationGrounder(KB)


def test_labels():
    assert citation_label(KB[0]) == "Article 19, Constitution of India"
    assert citation_label(KB[5]) == "Niranjan Shankar Golikari v. Century Spinning (1967)"


def test_article_keeps_subclause():
    assert grounder().resolve("Article 19(1)(g) – Right to practice any profession") == (
        "Article 19(1)(g), Constitution of India"
    )


def test_unknown_article_rejected():
    assert grounder().resolve("Article 300A") is None


def test_section_needs_matching_act():
    g = grounder()
    assert g.resolve("Section 27, Indian Contract Act, 1872 – restraint of trade") == (
        "Section 27, Indian Contract Act, 1872"
    )
    assert g.resolve("Section 17(c), Copyright Act, 1957") == "Section 17(c), Copyright Act, 1957"
    # Section 57 of the Copyright Act is not in this KB.
    assert g.resolve("Section 57, Copyright Act, 1957") is None
    # Section 17 exists in two Acts: ambiguous without the Act name.
    assert g.resolve("Section 17") is None
    # Section 2 must not match Section 27.
    assert g.resolve("Section 2, Indian Contract Act, 1872") == "Section 2, Indian Contract Act, 1872"


def test_wrong_act_rejected():
    # The executive summary once produced this confusion.
    assert grounder().resolve("Section 27 of the Copyright Act") is None


def test_case_with_wrong_reporter_is_canonicalised():
    assert grounder().resolve(
        "Niranjan Shankar Golikari v. Century Spinning & Weaving Co. Ltd., (1995) 4 SCC 335"
    ) == "Niranjan Shankar Golikari v. Century Spinning (1967)"


def test_fabricated_case_rejected():
    assert grounder().resolve("M/s. B. C. Enterprises v. M/s. S. K. Industries (2005) 4 SCC 1") is None


def test_ground_clause_analysis_moves_unverified():
    result = {
        "applicable_laws": {
            "constitutional_articles": ["Article 19(1)(g)"],
            "statutory_provisions": ["Section 27, Indian Contract Act, 1872", "Section 25F, Industrial Disputes Act, 1947"],
            "labour_laws": ["Industrial Disputes Act, 1947"],
            "judicial_precedents": ["University of Delhi v. Satyam, (2020) 2 SCC 123"],
        },
        "potential_violation": {"is_violation": True, "articles": ["Article 19(1)(g)", "Article 21"]},
    }
    out = grounder().ground_clause_analysis(result)
    assert out["applicable_laws"]["constitutional_articles"] == ["Article 19(1)(g), Constitution of India"]
    assert out["applicable_laws"]["statutory_provisions"] == ["Section 27, Indian Contract Act, 1872"]
    assert out["applicable_laws"]["labour_laws"] == []
    assert out["applicable_laws"]["judicial_precedents"] == []
    assert out["potential_violation"]["articles"] == ["Article 19(1)(g), Constitution of India"]
    assert set(out["unverified_citations"]) == {
        "Section 25F, Industrial Disputes Act, 1947",
        "Industrial Disputes Act, 1947",
        "University of Delhi v. Satyam, (2020) 2 SCC 123",
        "Article 21",
    }
