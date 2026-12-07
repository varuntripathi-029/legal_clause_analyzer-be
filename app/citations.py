"""Grounding of legal citations against the knowledge base.

The LLM is asked to cite only authorities present in the retrieved context,
but it still produces citations from memory (often with fabricated reporter
references). Everything it cites is checked here: citations that resolve to a
knowledge-base document are rewritten to that document's canonical label, and
the rest are moved to ``unverified_citations`` so the UI can show them as such.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

# Short keys used to recognise which Act a citation refers to.
_ACT_ALIASES: dict[str, tuple[str, ...]] = {
    "contract_act": ("contract act",),
    "copyright_act": ("copyright act", "copyright"),
    "constitution": ("constitution",),
}

_CASE_STOPWORDS = {
    "m/s", "ms", "m", "s", "ltd", "limited", "pvt", "private", "co", "company",
    "corp", "corporation", "the", "of", "and", "&", "india", "inc", "state",
    "union", "v", "vs", "versus",
}

_ARTICLE_RE = re.compile(r"\bart(?:icle)?s?\.?\s*(\d+[A-Z]?)((?:\s?\(\w{1,4}\))*)", re.IGNORECASE)
_SECTION_RE = re.compile(r"\b(?:section|sec\.?|s\.)\s*(\d+[A-Z]?)((?:\s?\(\w{1,4}\))*)", re.IGNORECASE)


def _with_subclause(label: str, kind: str, number: str, subclause: str) -> str:
    """Keep the cited sub-clause, e.g. 'Article 19' -> 'Article 19(1)(g)'."""
    subclause = subclause.replace(" ", "")
    if not subclause:
        return label
    prefix = "Article" if kind == "article" else "Section"
    return label.replace(f"{prefix} {number}", f"{prefix} {number}{subclause}", 1)


def _act_key(text: str) -> str | None:
    lowered = text.lower()
    for key, aliases in _ACT_ALIASES.items():
        if any(alias in lowered for alias in aliases):
            return key
    return None


def _first_party_tokens(case_name: str) -> set[str]:
    first = re.split(r"\s+(?:v\.?|vs\.?|versus)\s+", case_name, maxsplit=1, flags=re.IGNORECASE)[0]
    tokens = re.findall(r"[a-z0-9]+", first.lower())
    return {t for t in tokens if t not in _CASE_STOPWORDS and len(t) > 1}


@dataclass
class _Authority:
    label: str
    kind: str  # "article" | "section" | "case" | "note"
    number: str | None = None
    act: str | None = None
    party_tokens: set[str] = field(default_factory=set)


def citation_label(doc: dict) -> str:
    """Canonical, human-readable label for a knowledge-base document."""
    meta = doc.get("metadata", {})
    if meta.get("type") == "judgment":
        year = meta.get("year")
        citation = meta.get("citation")
        suffix = citation or (str(year) if year else "")
        return f"{meta.get('reference', 'Unknown case')}" + (f" ({suffix})" if suffix else "")
    reference = meta.get("reference", "")
    source = meta.get("source", "")
    return ", ".join(part for part in (reference, source) if part) or "Unknown source"


def _authority_from_doc(doc: dict) -> _Authority:
    meta = doc.get("metadata", {})
    label = citation_label(doc)
    reference = meta.get("reference", "")
    if meta.get("type") == "judgment":
        return _Authority(label=label, kind="case", party_tokens=_first_party_tokens(reference))
    article = _ARTICLE_RE.search(reference)
    if article:
        return _Authority(label=label, kind="article", number=article.group(1).upper())
    section = _SECTION_RE.search(reference)
    if section:
        return _Authority(
            label=label,
            kind="section",
            number=section.group(1).upper(),
            act=_act_key(meta.get("source", "")),
        )
    return _Authority(label=label, kind="note")


class CitationGrounder:
    """Resolves free-text citations to knowledge-base documents."""

    def __init__(self, kb_documents: list[dict]):
        self.authorities = [_authority_from_doc(doc) for doc in kb_documents]

    def resolve(self, citation: str) -> str | None:
        """Return the canonical KB label for ``citation`` or None if it is not in the KB."""
        if not citation or not citation.strip():
            return None
        text = citation.strip()

        # Exact label match (the model was asked to copy labels verbatim).
        for auth in self.authorities:
            if text.lower().startswith(auth.label.lower()):
                return auth.label

        # Case names: every distinctive token of the KB case's first party must appear.
        if re.search(r"\s(?:v\.?|vs\.?|versus)\s", text, re.IGNORECASE):
            cited_tokens = set(re.findall(r"[a-z0-9]+", text.lower()))
            for auth in self.authorities:
                if auth.kind == "case" and auth.party_tokens and auth.party_tokens <= cited_tokens:
                    return auth.label
            return None

        article = _ARTICLE_RE.search(text)
        if article:
            number = article.group(1).upper()
            for auth in self.authorities:
                if auth.kind == "article" and auth.number == number:
                    return _with_subclause(auth.label, "article", number, article.group(2))
            return None

        section = _SECTION_RE.search(text)
        if section:
            number = section.group(1).upper()
            act = _act_key(text)
            candidates = [a for a in self.authorities if a.kind == "section" and a.number == number]
            if act:
                candidates = [a for a in candidates if a.act == act]
            # Without an Act name the section number alone is ambiguous.
            if len(candidates) == 1 or (act and candidates):
                return _with_subclause(candidates[0].label, "section", number, section.group(2))
            return None

        return None

    def ground_list(self, citations: list[str]) -> tuple[list[str], list[str]]:
        """Split citations into (verified canonical labels, unverified originals)."""
        verified: list[str] = []
        unverified: list[str] = []
        for citation in citations or []:
            if not isinstance(citation, str):
                continue
            label = self.resolve(citation)
            if label:
                if label not in verified:
                    verified.append(label)
            elif citation.strip() and citation not in unverified:
                unverified.append(citation)
        return verified, unverified

    def ground_clause_analysis(self, result: dict) -> dict:
        """Ground applicable_laws and potential_violation.articles in place."""
        unverified: list[str] = []

        laws = result.get("applicable_laws") or {}
        for key in ("constitutional_articles", "statutory_provisions", "labour_laws", "judicial_precedents"):
            verified, rejected = self.ground_list(laws.get(key, []))
            laws[key] = verified
            unverified.extend(r for r in rejected if r not in unverified)
        result["applicable_laws"] = laws

        violation = result.get("potential_violation") or {}
        verified, rejected = self.ground_list(violation.get("articles", []))
        violation["articles"] = verified
        unverified.extend(r for r in rejected if r not in unverified)
        result["potential_violation"] = violation

        result["unverified_citations"] = unverified
        return result
