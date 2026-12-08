import asyncio
import json
import logging
import re
from pathlib import Path
from typing import AsyncGenerator

import numpy as np
import faiss
from fastembed import TextEmbedding
from app.citations import CitationGrounder, citation_label
from app.llm_client import RateLimitedLLM
from app.severity import SEVERITY_RUBRIC, calibrate_clause, summary_counts
from app.triage import (
    REVIEW,
    TRIAGE_SYSTEM_PROMPT,
    build_triage_prompt,
    parse_triage,
    quick_check_analysis,
)

logger = logging.getLogger(__name__)

# --- Configuration Constants ---
_EMBEDDING_MODEL_NAME = "BAAI/bge-base-en-v1.5"
_EMBEDDING_DIM = 768  # bge-base-en-v1.5 produces 768-dimensional embeddings
_GENERATIVE_MODEL_NAME = "openai/gpt-oss-120b"

# --- Retrieval confidence thresholds (L2 distance) ---
# bge embeddings are normalized, so L2² ≈ 2(1 - cosine).
# L2² ≤ 0.30 → cosine ≥ 0.85 → High
# 0.30 < L2² ≤ 0.50 → cosine 0.75-0.85 → Medium
# L2² > 0.50 → cosine < 0.75 → Low
_CLAUSE_TOP_K = 5
_SOURCE_CHAR_LIMIT = 1200  # per retrieved source in the prompt
_CLAUSE_PREVIEW_CHARS = 80  # per clause in the "all clauses" list

# Fields the server fills or overrides; the model is not asked for them.
_CLAUSE_SERVER_FIELDS = {
    "unverified_citations", "calibration_notes", "analysis_failed",
    "retrieval_confidence", "confidence_score", "analysis_depth",
}
_CLAUSE_FIELD_HINTS = {
    "severity_basis": "illegal_or_void|unfair_or_negotiable|standard",
    "risk_level": "High|Medium|Low|None",
    "llm_certainty": "integer 0-100",
}
_RETRIEVAL_HIGH_THRESHOLD = 0.30
_RETRIEVAL_MEDIUM_THRESHOLD = 0.50

# --- Patterns for contract preprocessing (Item 3) ---
_SIGNATURE_PATTERNS = [
    r"(?i)^\s*employee\s*signature\s*[:._\s-]*$",
    r"(?i)^\s*authorized\s*signatory\s*[:._\s-]*$",
    r"(?i)^\s*employer\s*signature\s*[:._\s-]*$",
    r"(?i)^\s*witness\s*[:._\s-]*.*$",
    r"(?i)^\s*signature\s*[:._\s-]*$",
    r"(?i)^\s*sign\s*[:._\s-]*$",
    r"(?i)^\s*date\s*[:._\s-]*$",
    r"(?i)^\s*name\s*[:._\s-]*$",
    r"(?i)^\s*designation\s*[:._\s-]*$",
    r"(?i)^\s*employee\s*id\s*[:._\s-]*$",
    r"(?i)^\s*place\s*[:._\s-]*$",
    r"(?i)^\s*\[?\s*seal\s*\]?\s*$",
    r"(?i)^\s*\[?\s*stamp\s*\]?\s*$",
    r"(?i)^\s*company\s*seal\s*$",
]

_NOISE_PATTERNS = [
    r"(?i)^\s*page\s+\d+\s*(of\s+\d+)?\s*$",            # Page 1 of 5
    r"^\s*-?\s*\d+\s*-?\s*$",                             # Isolated page numbers
    r"(?i)^\s*confidential\s*$",                           # Confidential headers
    r"(?i)^\s*private\s*&?\s*confidential\s*$",
    r"(?i)^\s*strictly\s+confidential\s*$",
    r"(?i)^\s*for\s+internal\s+use\s+only\s*$",
    r"(?i)^\s*draft\s*$",
    r"(?i)^\s*_{3,}\s*$",                                  # Underline-only lines
    r"^\s*[-=]{3,}\s*$",                                   # Separator lines
]


class LegalRAGPipeline:
    def __init__(
        self,
        groq_api_key: str,
        tokens_per_minute: int = 8000,
        max_retries: int = 6,
        cache_size: int = 256,
        concurrency: int = 5,
        model_name: str = "",
        reasoning_effort: str = "",
        triage_model: str = "",
        triage_tokens_per_minute: int = 8000,
        batch_size: int = 4,
    ):
        """Initializes the RAG Pipeline with fastembed (local CPU) and Groq (LPU)."""
        logger.info("Initializing Legal RAG Pipeline (fastembed + Groq)...")

        # Groq client wrapped with a token budget, 429-aware retries and a cache.
        self.llm = RateLimitedLLM(
            api_key=groq_api_key,
            tokens_per_minute=tokens_per_minute,
            max_retries=max_retries,
            cache_size=cache_size,
        )
        self.concurrency = max(1, concurrency)
        self.reasoning_effort = reasoning_effort.strip().lower()
        self.batch_size = max(1, batch_size)
        # Triage runs on a small model with its own quota, so it does not use the main model's budget.
        self.triage_model = triage_model.strip()
        self.triage_llm = (
            RateLimitedLLM(
                api_key=groq_api_key,
                tokens_per_minute=triage_tokens_per_minute,
                max_retries=max_retries,
                cache_size=cache_size,
            )
            if self.triage_model
            else None
        )
        self.model_name = model_name or _GENERATIVE_MODEL_NAME

        # Local CPU embedding model — no network calls needed
        logger.info("Loading local embedding model: %s", _EMBEDDING_MODEL_NAME)
        self.embedding_model = TextEmbedding(model_name=_EMBEDDING_MODEL_NAME)
        logger.info("Embedding model loaded successfully.")

        self.kb_documents = []
        self.grounder = CitationGrounder([])
        self.index = None

        logger.info("RAG Pipeline object created. Call await startup() to initialize.")

    async def startup(self):
        """Async initialization for the RAG Pipeline."""
        self._load_knowledge_base()
        await self._build_faiss_index()
        logger.info("RAG Pipeline initialized successfully.")

    def _generate_embeddings(self, texts: list[str]) -> np.ndarray:
        """Generate vector embeddings locally on CPU using fastembed."""
        if not texts:
            return np.empty((0, _EMBEDDING_DIM), dtype=np.float32)

        embeddings = list(self.embedding_model.embed(texts))
        return np.array(embeddings, dtype=np.float32)

    @staticmethod
    def normalize_kb_document(raw: dict) -> dict | None:
        """Bring statute and case entries into one shape.

        Every document gets ``text`` (shown to the LLM), ``embed_text`` (indexed),
        ``title`` (canonical citation label) and ``metadata``. Case entries in
        cases.json have no ``text`` field, so without this they were silently
        dropped from the index.
        """
        if raw.get("case_name"):
            key_points = raw.get("key_points") or []
            topics = raw.get("topics") or []
            articles = raw.get("articles") or []
            parts = [
                f"{raw['case_name']} ({raw.get('year', 'n.d.')}, {raw.get('court', 'Unknown court')}).",
                raw.get("summary", ""),
            ]
            if key_points:
                parts.append("Key points: " + "; ".join(key_points) + ".")
            if articles:
                parts.append("Provisions discussed: " + ", ".join(articles) + ".")
            text = " ".join(p for p in parts if p).strip()
            doc = {
                "id": raw.get("id"),
                "text": text,
                "embed_text": " ".join(
                    [text, " ".join(topics), raw.get("embedding_text") or ""]
                ).strip(),
                "metadata": {
                    "source": raw.get("court", "Unknown court"),
                    "reference": raw["case_name"],
                    "type": "judgment",
                    "year": raw.get("year"),
                    "citation": raw.get("citation"),
                    "topics": topics,
                },
            }
        else:
            text = (raw.get("text") or "").strip()
            if not text:
                return None
            metadata = dict(raw.get("metadata") or {})
            doc = {
                "id": raw.get("id"),
                "text": text,
                "embed_text": f"{metadata.get('source', '')} {metadata.get('reference', '')}. {text}".strip(),
                "metadata": metadata,
            }

        if not doc["text"]:
            return None
        doc["title"] = citation_label(doc)
        return doc

    def _load_knowledge_base(self):
        """Loads JSON seed data from the data directory."""
        data_dir = Path("data")
        raw_docs: list[dict] = []

        for filename in ("legal_kb.json", "cases.json"):
            try:
                with open(data_dir / filename, "r", encoding="utf-8") as f:
                    raw_docs.extend(json.load(f))
            except FileNotFoundError as e:
                logger.warning(f"Knowledge base file missing: {e}.")

        self.kb_documents = [
            doc for doc in (self.normalize_kb_document(raw) for raw in raw_docs) if doc
        ]
        self.grounder = CitationGrounder(self.kb_documents)
        logger.info(
            "Loaded %d KB documents (%d judgments).",
            len(self.kb_documents),
            sum(1 for d in self.kb_documents if d["metadata"].get("type") == "judgment"),
        )

    async def _build_faiss_index(self):
        """Embeds the knowledge base and builds the FAISS vector search index."""
        if not self.kb_documents:
            return

        texts = [doc.get("embed_text") or doc.get("text", "") for doc in self.kb_documents]

        logger.info(f"Generating embeddings for {len(texts)} KB documents locally via fastembed...")
        embeddings_np = self._generate_embeddings(texts)

        self.index = faiss.IndexFlatL2(_EMBEDDING_DIM)
        self.index.add(embeddings_np)

        logger.info(f"FAISS index built with {self.index.ntotal} vectors.")

    # ------------------------------------------------------------------
    # Document Preprocessing (Item 3)
    # ------------------------------------------------------------------
    @staticmethod
    def preprocess_contract_text(text: str) -> str:
        """Remove non-contractual noise from raw document text.

        Strips signature blocks, page headers/footers, page numbers,
        company seals, blank OCR fragments, and isolated labels that
        should never reach the LLM for analysis.
        """
        lines = text.split("\n")
        cleaned: list[str] = []
        all_patterns = _SIGNATURE_PATTERNS + _NOISE_PATTERNS

        for line in lines:
            stripped = line.strip()

            # Skip blank or near-blank lines (< 3 meaningful chars)
            meaningful = re.sub(r"[^a-zA-Z0-9]", "", stripped)
            if len(meaningful) < 3:
                continue

            # Skip lines matching any noise/signature pattern
            if any(re.match(pat, stripped) for pat in all_patterns):
                continue

            cleaned.append(line)

        result = "\n".join(cleaned).strip()

        # Remove trailing signature blocks (everything after the last
        # substantive clause, identified by common signature-area markers)
        sig_block_pattern = r"(?i)\n\s*(IN\s+WITNESS\s+WHEREOF|SIGNED\s+AND\s+DELIVERED|EXECUTED\s+ON|FOR\s+AND\s+ON\s+BEHALF)\b.*$"
        result = re.sub(sig_block_pattern, "", result, flags=re.DOTALL).strip()

        return result

    # ------------------------------------------------------------------
    # Retrieval
    # ------------------------------------------------------------------
    async def smart_retrieve(self, query: str, top_k: int = 3) -> tuple[list[dict], float]:
        """Embeds the query and searches the FAISS index for the most relevant context."""
        if self.index is None or self.index.ntotal == 0:
            return [], 2.0

        query_vec = self._generate_embeddings([query])
        distances, indices = self.index.search(query_vec, top_k)

        results = []
        best_l2_distance = float(distances[0][0]) if len(distances[0]) > 0 else 2.0

        for dist, idx in zip(distances[0], indices[0]):
            if idx != -1 and idx < len(self.kb_documents):
                doc = self.kb_documents[idx].copy()
                doc["_distance"] = float(dist)
                results.append(doc)

        return results, best_l2_distance

    @staticmethod
    def _verified_authorities(analysis: dict) -> str:
        laws = analysis.get("applicable_laws") or {}
        labels = [label for key in ("constitutional_articles", "statutory_provisions", "labour_laws", "judicial_precedents") for label in laws.get(key, [])]
        return "; ".join(labels) if labels else "none"

    @staticmethod
    def format_sources(docs: list[dict]) -> str:
        """Render retrieved documents as numbered, labelled sources for the prompt."""
        def clip(text: str) -> str:
            return text if len(text) <= _SOURCE_CHAR_LIMIT else text[:_SOURCE_CHAR_LIMIT].rsplit(" ", 1)[0] + " [...]"

        return "\n\n".join(
            f"[S{i}] {doc.get('title', 'Unknown source')}\n{clip(doc.get('text', ''))}"
            for i, doc in enumerate(docs, start=1)
        )

    @staticmethod
    def _compute_retrieval_confidence(best_l2_distance: float, context_docs: list[dict]) -> dict:
        """Convert raw L2 distance into a qualitative retrieval confidence object.

        Returns a dict with 'level' and 'reason' suitable for the
        RetrievalConfidence schema.
        """
        num_docs = len(context_docs)

        if best_l2_distance <= _RETRIEVAL_HIGH_THRESHOLD:
            level = "High"
            reason = (
                f"Retrieved {num_docs} highly relevant legal provisions "
                f"with strong semantic match."
            )
        elif best_l2_distance <= _RETRIEVAL_MEDIUM_THRESHOLD:
            level = "Medium"
            reason = (
                f"Retrieved {num_docs} moderately relevant legal provisions. "
                f"The clause may touch on areas not fully covered by the knowledge base."
            )
        else:
            level = "Low"
            reason = (
                f"Retrieved {num_docs} legal provisions with limited semantic match. "
                f"The clause may address areas outside the current knowledge base coverage."
            )

        return {"level": level, "reason": reason}

    # ------------------------------------------------------------------
    # Contract Summary (Item 1 — prerequisite)
    # ------------------------------------------------------------------
    async def generate_contract_summary(self, contract_text: str) -> str:
        """Generate a concise 3-5 sentence summary of the entire contract.

        This summary is provided to the LLM during each clause analysis
        so it understands the full contract context.
        """
        try:
            content = await self.llm.complete(
                completion_estimate=800,
                model=self.model_name,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "You are an expert Indian employment law analyst. "
                            "Summarize the following employment contract in 3-5 sentences. "
                            "Focus on: parties involved, key obligations, compensation structure, "
                            "restrictive covenants, and any unusual or one-sided provisions."
                        ),
                    },
                    {"role": "user", "content": contract_text},
                ],
                temperature=0.1,
                max_tokens=500,
            )
            return content.strip()
        except Exception as e:
            logger.error(f"Failed to generate contract summary: {e}")
            return "Unable to generate contract summary."

    # ------------------------------------------------------------------
    # Context-Aware Clause Analysis (Items 1, 2, 4, 5, 6, 9)
    # ------------------------------------------------------------------
    @staticmethod
    def _clause_instructions(json_template: str, batch: bool) -> str:
        """System prompt for clause analysis, shared by single and batched calls."""
        rules = (
            "You are an expert Indian Corporate and Constitutional Lawyer.\n\n"
            "Analyze the provided employment contract clause for violations of the "
            "Constitution of India (Fundamental Rights), the Indian Contract Act, 1872, "
            "and other applicable Indian labour laws.\n\n"
            "CONTEXT AWARENESS (CRITICAL):\n"
            "- Do NOT analyze this clause in complete isolation.\n"
            "- Consider the clause in the context of the entire employment agreement.\n"
            "- Previous or subsequent clauses may strengthen, weaken, or alter the legal interpretation.\n"
            "- If another clause materially affects your reasoning, explicitly mention the relationship in cross_clause_notes.\n\n"
            "APPLICABLE LAWS (CRITICAL — Item 4):\n"
            "- Only include constitutional provisions, statutes, labour laws, or judicial precedents "
            "that are genuinely applicable to this clause.\n"
            "- If no specific legal authority directly applies, return empty lists rather than "
            "guessing or selecting loosely related provisions.\n"
            "- Categorize each cited authority into: constitutional_articles, statutory_provisions, "
            "labour_laws, or judicial_precedents.\n\n"
            + SEVERITY_RUBRIC +
            "CERTAINTY:\n"
            "- llm_certainty is your honest certainty (0-100) about the legal principles applied, reflecting "
            "legal clarity, how directly the retrieved authority applies, and ambiguity of the wording. "
            "Lower it when the outcome depends on judicial discretion; do not default to 70-80.\n\n"
            "CITATION RULES (CRITICAL):\n"
            "- In applicable_laws and potential_violation.articles, cite ONLY authorities that appear "
            "in RETRIEVED LEGAL CONTEXT, copying the label exactly as written after [S#] "
            "(you may add a sub-clause, e.g. 'Article 19(1)(g), Constitution of India').\n"
            "- Never invent case names or reporter citations. If you believe an authority applies but it "
            "is not in the retrieved context, mention it in legal_reasoning as 'outside the knowledge base' "
            "and do NOT list it in applicable_laws.\n"
            "- Every citation is verified after you respond; unverifiable ones are removed.\n\n"
            "RETRIEVAL REASONING (Item 9):\n"
            "- For each retrieved legal source used, provide a concise one-line explanation "
            "of why it was relevant (e.g. \"Matched 'non-compete' with Section 27 (restraint of trade).\").\n"
            "- Place these in the retrieval_reasoning array.\n\n"
            "CROSS-CLAUSE NOTES (Item 1):\n"
            "- If this clause independently violates the law, state so.\n"
            "- If it reinforces another clause, creates an unlawful combination, "
            "or forms part of a broader restrictive pattern, note that.\n"
            "- Example: 'This clause alone may appear valid, however when combined with "
            "Clause 3 it effectively restrains employment.'\n\n"
        )
        if batch:
            return (
                rules
                + "BATCH MODE:\n"
                "- Analyse EACH clause under CLAUSES TO ANALYZE independently, using the sources listed for it.\n"
                "- Sources are shared across the batch and numbered [S#]; cite them by their label.\n"
                "- Keep legal_reasoning to at most 4 sentences per clause.\n\n"
                "Return ONLY JSON of the form {\"analyses\": [ ... ]} with one object per clause, each with "
                f"\"clause_number\" (integer) plus exactly these keys and value types:\n{json_template}"
            )
        return rules + f"Return ONLY a JSON object with exactly these keys and value types:\n{json_template}"

    def _finalize_clause_result(self, result: dict, best_l2_distance: float, context_docs: list[dict]) -> dict:
        """Ground citations, calibrate severity and compute the hybrid confidence."""
        result["retrieval_confidence"] = self._compute_retrieval_confidence(best_l2_distance, context_docs)
        result = self.grounder.ground_clause_analysis(result)
        result = calibrate_clause(result)
        retrieval_score = max(0.0, min(1.0, 1.0 - (best_l2_distance / 2.0)))
        try:
            llm_cert_val = int(float(result.get("llm_certainty", 50)))
        except (TypeError, ValueError):
            llm_cert_val = 50
        llm_cert_float = max(0.0, min(1.0, llm_cert_val / 100.0))
        result["llm_certainty"] = llm_cert_val
        result["confidence_score"] = int(((retrieval_score * 0.4) + (llm_cert_float * 0.6)) * 100)
        result.setdefault("analysis_depth", "full")
        return result

    async def analyze_clause(
        self,
        clause_text: str,
        clause_index: int,
        total_clauses: int,
        contract_summary: str,
        previous_analyses: list[dict],
        all_clauses: list[str],
    ) -> dict:
        """Analyze a clause with full contract context, cross-clause awareness,
        categorized law output, calibrated confidence, and retrieval explanations.
        """
        from app.schemas import ClauseAnalysis, compact_json_template

        # 1. Retrieve specific legal context (local embedding + FAISS, ~15ms)
        context_docs, best_l2_distance = await self.smart_retrieve(clause_text, top_k=_CLAUSE_TOP_K)
        context_text = self.format_sources(context_docs)

        # 3. Build previous-clause context for cross-clause reasoning (Item 1)
        prev_context = ""
        if previous_analyses:
            prev_summaries = []
            for i, prev in enumerate(previous_analyses):
                prev_summaries.append(
                    f"Clause {i + 1}: {prev.get('clause_summary', 'N/A')} "
                    f"[Risk: {prev.get('risk_level', 'N/A')}]"
                )
            prev_context = "\n".join(prev_summaries)

        # 4. Build all-clauses reference list
        clauses_list = "\n".join(
            f"Clause {i + 1}: {c[:_CLAUSE_PREVIEW_CHARS]}{'...' if len(c) > _CLAUSE_PREVIEW_CHARS else ''}"
            for i, c in enumerate(all_clauses)
        )

        # 5. Build the comprehensive system prompt
        json_schema = compact_json_template(ClauseAnalysis, _CLAUSE_SERVER_FIELDS, _CLAUSE_FIELD_HINTS)

        system_instruction = self._clause_instructions(json_schema, batch=False)

        # 6. Build the user prompt with full context
        prompt_parts = [
            f"CONTRACT SUMMARY:\n{contract_summary}",
            f"\nALL CLAUSES IN THIS CONTRACT:\n{clauses_list}",
        ]
        if prev_context:
            prompt_parts.append(f"\nPREVIOUSLY ANALYZED CLAUSES:\n{prev_context}")
        prompt_parts.append(f"\nRETRIEVED LEGAL CONTEXT:\n{context_text}")
        prompt_parts.append(
            f"\nCLAUSE TO ANALYZE (Clause {clause_index + 1} of {total_clauses}):\n{clause_text}"
        )

        prompt = "\n".join(prompt_parts)

        # 7. Call Groq LPU
        try:
            content = await self.llm.complete(
                model=self.model_name,
                messages=[
                    {"role": "system", "content": system_instruction},
                    {"role": "user", "content": prompt},
                ],
                response_format={"type": "json_object"},
                temperature=0.1,
                **self._reasoning_kwargs(self.model_name),
            )

            result = json.loads(content)
            return self._finalize_clause_result(result, best_l2_distance, context_docs)

        except Exception as e:
            logger.error(f"Error during Groq analysis: {e}")
            return self._failed_clause_analysis()

    @staticmethod
    def _failed_clause_analysis() -> dict:
        """Placeholder result for a clause that could not be analysed."""
        return {
            "analysis_failed": True,
            "clause_summary": "Error analyzing clause.",
            "potential_violation": {"is_violation": False, "articles": []},
            "applicable_laws": {
                "constitutional_articles": [],
                "statutory_provisions": [],
                "labour_laws": [],
                "judicial_precedents": [],
            },
            "legal_reasoning": "This clause could not be analysed because the language model was unavailable. Please retry.",
            "risk_level": "None",
            "llm_certainty": 0,
            "confidence_score": 0,
            "retrieval_confidence": {"level": "Low", "reason": "Analysis failed."},
            "retrieval_reasoning": [],
            "cross_clause_notes": [],
            "unverified_citations": [],
            "severity_basis": "unfair_or_negotiable",
            "calibration_notes": [],
        }

    def _reasoning_kwargs(self, model: str, effort: str | None = None) -> dict:
        """reasoning_effort for models that support it (gpt-oss); reasoning is most of their output."""
        effort = self.reasoning_effort if effort is None else effort
        if effort in ("low", "medium", "high") and model.startswith("openai/gpt-oss"):
            return {"reasoning_effort": effort}
        return {}

    async def triage_contract(self, contract_text: str, clauses: list[str]) -> tuple[str, dict[int, dict]]:
        """Summarise the contract and label each clause 'standard' or 'review' in one small-model call.

        Falls back to a main-model summary with every clause marked for review when
        triage is disabled or fails.
        """
        if self.triage_llm is not None:
            try:
                content = await self.triage_llm.complete(
                    completion_estimate=1200,
                    model=self.triage_model,
                    messages=[
                        {"role": "system", "content": TRIAGE_SYSTEM_PROMPT},
                        {"role": "user", "content": build_triage_prompt(contract_text, clauses)},
                    ],
                    response_format={"type": "json_object"},
                    temperature=0.0,
                    **self._reasoning_kwargs(self.triage_model, "low"),
                )
                summary, labels = parse_triage(content, clauses)
                if summary:
                    return summary, labels
                logger.warning("Triage returned no summary; generating one separately.")
                return await self.generate_contract_summary(contract_text), labels
            except Exception as e:
                logger.error("Clause triage failed; reviewing every clause: %s", e)
        summary = await self.generate_contract_summary(contract_text)
        return summary, {i: {"label": REVIEW} for i in range(len(clauses))}

    async def analyze_clause_batch(
        self,
        indices: list[int],
        clauses: list[str],
        contract_summary: str,
    ) -> dict[int, dict]:
        """Analyse several clauses in one main-model call with a shared, de-duplicated source list.

        Clauses the model leaves out (or a failed call) fall back to single-clause analysis.
        """
        from app.schemas import ClauseAnalysis, compact_json_template

        sources: list[dict] = []
        source_ids: dict[str, int] = {}
        per_clause: dict[int, tuple[list[dict], float, list[int]]] = {}
        for i in indices:
            docs, best = await self.smart_retrieve(clauses[i], top_k=_CLAUSE_TOP_K)
            numbers = []
            for doc in docs:
                key = doc.get("title") or doc.get("text", "")[:80]
                if key not in source_ids:
                    sources.append(doc)
                    source_ids[key] = len(sources)
                numbers.append(source_ids[key])
            per_clause[i] = (docs, best, numbers)

        clauses_list = "\n".join(
            f"Clause {n + 1}: {c[:_CLAUSE_PREVIEW_CHARS]}{'...' if len(c) > _CLAUSE_PREVIEW_CHARS else ''}"
            for n, c in enumerate(clauses)
        )
        to_analyze = "\n\n".join(
            f"Clause {i + 1} (relevant sources: {', '.join(f'S{n}' for n in per_clause[i][2]) or 'none'}):\n{clauses[i]}"
            for i in indices
        )
        prompt = (
            f"CONTRACT SUMMARY:\n{contract_summary}\n\n"
            f"ALL CLAUSES IN THIS CONTRACT:\n{clauses_list}\n\n"
            f"RETRIEVED LEGAL CONTEXT:\n{self.format_sources(sources)}\n\n"
            f"CLAUSES TO ANALYZE:\n{to_analyze}"
        )
        json_template = compact_json_template(ClauseAnalysis, _CLAUSE_SERVER_FIELDS, _CLAUSE_FIELD_HINTS)

        results: dict[int, dict] = {}
        try:
            content = await self.llm.complete(
                completion_estimate=900 * len(indices),
                model=self.model_name,
                messages=[
                    {"role": "system", "content": self._clause_instructions(json_template, batch=True)},
                    {"role": "user", "content": prompt},
                ],
                response_format={"type": "json_object"},
                temperature=0.1,
                **self._reasoning_kwargs(self.model_name),
            )
            for item in json.loads(content).get("analyses") or []:
                try:
                    i = int(item.pop("clause_number")) - 1
                except (KeyError, TypeError, ValueError):
                    continue
                if i in per_clause and i not in results:
                    docs, best, _ = per_clause[i]
                    results[i] = self._finalize_clause_result(item, best, docs)
        except Exception as e:
            logger.error("Batch analysis failed for clauses %s: %s", [i + 1 for i in indices], e)

        missing = [i for i in indices if i not in results]
        if missing:
            logger.warning("Batch omitted clauses %s; analysing them individually.", [i + 1 for i in missing])
            for i in missing:
                results[i] = await self.analyze_clause(
                    clause_text=clauses[i],
                    clause_index=i,
                    total_clauses=len(clauses),
                    contract_summary=contract_summary,
                    previous_analyses=[],
                    all_clauses=clauses,
                )
        return results

    async def analyze_contract(
        self,
        clauses: list[str],
        contract_text: str,
    ) -> AsyncGenerator[dict, None]:
        """Full contract analysis as a stream of events.

        Yields {"type": "summary"}, then one {"type": "clause"} per clause
        (quick-check clauses first, then reviewed clauses as their batches
        finish), then {"type": "executive_summary"}.
        """
        summary, labels = await self.triage_contract(contract_text, clauses)
        yield {"type": "summary", "text": summary}

        analyses: dict[int, dict] = {}
        review = [i for i in range(len(clauses)) if labels.get(i, {}).get("label", REVIEW) == REVIEW]
        for i in range(len(clauses)):
            if i not in review:
                analyses[i] = quick_check_analysis(labels[i])
                yield {"type": "clause", "index": i, "clause": clauses[i], "analysis": analyses[i]}

        batches = [review[k:k + self.batch_size] for k in range(0, len(review), self.batch_size)]
        semaphore = asyncio.Semaphore(self.concurrency)

        async def run(batch: list[int]) -> dict[int, dict]:
            async with semaphore:
                try:
                    return await self.analyze_clause_batch(batch, clauses, summary)
                except Exception:
                    logger.exception("Batch %s failed", [i + 1 for i in batch])
                    return {i: self._failed_clause_analysis() for i in batch}

        tasks = [asyncio.create_task(run(b)) for b in batches]
        try:
            for finished in asyncio.as_completed(tasks):
                for i, analysis in sorted((await finished).items()):
                    analyses[i] = analysis
                    yield {"type": "clause", "index": i, "clause": clauses[i], "analysis": analysis}
        finally:
            for task in tasks:
                task.cancel()

        ordered = [analyses[i] for i in sorted(analyses)]
        executive = await self.generate_executive_summary(
            contract_summary=summary, clause_analyses=ordered, all_clauses=clauses
        )
        yield {"type": "executive_summary", "summary": executive}

    async def analyze_clauses_concurrently(
        self,
        clauses: list[str],
        contract_summary: str,
    ) -> AsyncGenerator[tuple[int, dict], None]:
        """Analyse clauses in parallel and yield (index, analysis) as each finishes.

        Concurrency is capped by ``self.concurrency``; the shared token budget in
        ``self.llm`` paces requests to the provider's per-minute limit, so on a
        small quota clauses queue rather than fail. Cross-clause context comes
        from the full clause list in every prompt and from the executive summary.
        """
        semaphore = asyncio.Semaphore(self.concurrency)

        async def run(i: int, clause: str) -> tuple[int, dict]:
            async with semaphore:
                try:
                    analysis = await self.analyze_clause(
                        clause_text=clause,
                        clause_index=i,
                        total_clauses=len(clauses),
                        contract_summary=contract_summary,
                        previous_analyses=[],
                        all_clauses=clauses,
                    )
                except Exception:
                    logger.exception("Failed to analyse clause %d", i)
                    analysis = self._failed_clause_analysis()
                return i, analysis

        tasks = [asyncio.create_task(run(i, c)) for i, c in enumerate(clauses)]
        try:
            for finished in asyncio.as_completed(tasks):
                yield await finished
        finally:
            for task in tasks:
                task.cancel()

    # ------------------------------------------------------------------
    # Executive Summary (Items 7 & 8)
    # ------------------------------------------------------------------
    async def generate_executive_summary(
        self,
        contract_summary: str,
        clause_analyses: list[dict],
        all_clauses: list[str],
    ) -> dict:
        """Generate a contract-level executive summary after all clause analyses.

        This identifies cross-clause interactions, systemic risks, and provides
        actionable recommendations.
        """
        from app.schemas import ExecutiveSummary, compact_json_template

        # Build a compact representation of all clause analyses
        analyses_text = []
        for i, analysis in enumerate(clause_analyses):
            clause_ref = f"Clause {i + 1}"
            if analysis.get("analysis_failed"):
                analyses_text.append(f"{clause_ref}: ANALYSIS FAILED - not assessed; do not draw conclusions about it.\n")
                continue
            analyses_text.append(
                f"{clause_ref}:\n"
                f"  Summary: {analysis.get('clause_summary', 'N/A')}\n"
                f"  Risk: {analysis.get('risk_level', 'N/A')}\n"
                f"  Violation: {analysis.get('potential_violation', {}).get('is_violation', False)}\n"
                f"  Severity basis: {analysis.get('severity_basis', 'unknown')}\n"
                f"  Cross-clause notes: {analysis.get('cross_clause_notes', [])}\n"
                f"  Verified authorities: {self._verified_authorities(analysis)}\n"
            )

        json_schema = compact_json_template(
            ExecutiveSummary,
            {"unverified_citations", "failed_clauses"},
            {"overall_risk_level": "High|Medium|Low|None", "overall_risk_score": "integer 0-100"},
        )

        system_instruction = (
            "You are an expert Indian Corporate and Constitutional Lawyer.\n\n"
            "Generate an executive summary of the entire employment contract based on "
            "the individual clause analyses provided below.\n\n"
            "CROSS-CLAUSE REASONING (Item 8 — CRITICAL):\n"
            "- Explicitly identify interactions between clauses.\n"
            "- Examples:\n"
            "  • Certificate retention + employment bond together create coercive employment restrictions.\n"
            "  • Non-compete + certificate retention together significantly restrict occupational freedom.\n"
            "  • Dispute waiver + unilateral CEO decision together substantially reduce access to legal remedies.\n"
            "  • Multiple discriminatory provisions may indicate a broader pattern of unfair employment practices.\n"
            "- Reason about combined effects rather than treating each clause independently.\n\n"
            "SEVERITY: Each clause has a severity basis. Only 'illegal_or_void' clauses are violations or "
            "unenforceable; 'unfair_or_negotiable' clauses are negotiation points; 'standard' clauses are "
            "customary. Set overall_risk_level from this mix rather than from the number of clauses, and "
            "focus recommended_actions on the illegal and unfair clauses.\n\n"
            "CITATIONS: In constitutional_issues, use only authorities listed under 'Verified authorities' "
            "for the clauses, copying their labels exactly. Do not introduce new statutes or cases.\n\n"
            "The report should:\n"
            "- Summarize the contract as a whole.\n"
            "- Identify patterns across multiple clauses.\n"
            "- Explain how clauses interact.\n"
            "- Highlight systemic risks.\n"
            "- Provide actionable recommendations before signing.\n\n"
            f"You MUST return a valid JSON object matching this exact schema:\n{json_schema}\n\n"
            "Return ONLY the JSON object, no other text."
        )

        prompt = (
            f"CONTRACT SUMMARY:\n{contract_summary}\n\n"
            f"ALL CLAUSE ANALYSES:\n{''.join(analyses_text)}"
        )

        try:
            content = await self.llm.complete(
                completion_estimate=2000,
                model=self.model_name,
                messages=[
                    {"role": "system", "content": system_instruction},
                    {"role": "user", "content": prompt},
                ],
                response_format={"type": "json_object"},
                temperature=0.2,
                **self._reasoning_kwargs(self.model_name),
            )

            summary = json.loads(content)
            verified, rejected = self.grounder.ground_list(summary.get("constitutional_issues", []))
            summary["constitutional_issues"] = verified
            summary["unverified_citations"] = rejected
            # Counts come from the calibrated clause results, not the model's own tally.
            summary.update(summary_counts(clause_analyses))
            return summary

        except Exception as e:
            logger.error(f"Error generating executive summary: {e}")
            return {
                "overall_risk_score": 0,
                "overall_risk_level": "None",
                "critical_violations": 0,
                "moderate_concerns": 0,
                "unenforceable_clauses": [],
                "constitutional_issues": [],
                "most_serious_issue": None,
                "cross_clause_observations": [],
                "recommended_actions": [
                    "Executive summary generation failed. "
                    "Please review the individual clause analyses."
                ],
            }

    # ------------------------------------------------------------------
    # Chat Streaming
    # ------------------------------------------------------------------
    async def stream_chat(
        self,
        query: str,
        history: list[dict],
        system_instruction: str,
    ) -> AsyncGenerator[str, None]:
        """Stream a chat response via Groq with RAG-augmented context."""
        context_docs, _ = await self.smart_retrieve(query, top_k=3)
        context_text = (
            self.format_sources(context_docs)
            if context_docs
            else "No specific legal context found for this query."
        )

        messages = [
            {"role": "system", "content": system_instruction},
            {"role": "user", "content": f"[RETRIEVED LEGAL CONTEXT]\n{context_text}"},
            {"role": "assistant", "content": "I have noted the relevant legal provisions. How can I help?"},
        ]

        for msg in history:
            messages.append({"role": msg["role"], "content": msg["content"]})

        messages.append({"role": "user", "content": query})

        stream = await self.llm.stream(
            model=self.model_name,
            messages=messages,
            temperature=0.3,
        )

        async for chunk in stream:
            delta = chunk.choices[0].delta
            if delta.content:
                yield delta.content

    # ------------------------------------------------------------------
    # Clause Splitting
    # ------------------------------------------------------------------
    @staticmethod
    def split_clauses(text: str) -> list[str]:
        """Split raw contract text into individual clauses."""
        # Try numbered / lettered clause splitting first.
        pattern = r"""
            (?:                          # clause-number variants
                ^\s*\d+[\.\\)]\s          # 1. or 1)
              | ^\s*\([a-zA-Z0-9]+\)\s   # (a) or (1)
              | ^\s*[a-zA-Z][\.\\)]\s      # a. or a)
            )
        """
        splits = re.split(pattern, text, flags=re.MULTILINE | re.VERBOSE)
        clauses = [c.strip() for c in splits if c and c.strip()]

        # Fallback: if we only got a single block, split on sentence endings.
        if len(clauses) <= 1:
            clauses = [
                s.strip()
                for s in re.split(r"(?<=[.;])\s+", text)
                if s.strip()
            ]

        return clauses