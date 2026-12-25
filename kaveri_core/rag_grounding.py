"""RAG Grounding Engine — Retrieval-Augmented Generation for hallucination reduction.

Research basis (2026):
- RAG reduces hallucinations by >40% (CMarix 2026 stats, Stanford AI Index 2026)
- Vanilla RAG fails 40% of the time on retrieval — we add confidence gating and
  abstention: penalize confident errors, reward saying "I don't know"
- Groundedness scoring: every generated answer is checked against retrieved context
  before being returned to the user

Design:
- Ingest documents into a lightweight in-memory vector store (token-overlap + BM25-lite)
- Retrieve top-K relevant chunks for a query
- Score generated answers for grounding (what fraction of answer tokens appear in context)
- Return abstention flag when grounding is below threshold
"""
from __future__ import annotations

import hashlib
import math
import re
import time
from dataclasses import dataclass, field
from typing import Any


def _tokenize(text: str) -> list[str]:
    return [t.lower() for t in re.findall(r"\w+", text) if len(t) > 2]


def _tfidf_score(query_tokens: list[str], doc_tokens: list[str]) -> float:
    """Simple TF-IDF-ish relevance score (BM25-lite)."""
    if not query_tokens or not doc_tokens:
        return 0.0
    doc_set = set(doc_tokens)
    matches = sum(1 for t in query_tokens if t in doc_set)
    if matches == 0:
        return 0.0
    tf = matches / len(doc_tokens)
    idf = math.log(1 + len(query_tokens) / max(matches, 1))
    return tf * idf


@dataclass
class Document:
    id: str
    text: str
    source: str
    metadata: dict[str, Any] = field(default_factory=dict)
    tokens: list[str] = field(default_factory=list)
    added_at: float = field(default_factory=time.time)


@dataclass
class RetrievedChunk:
    doc_id: str
    text: str
    source: str
    score: float
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class GroundingResult:
    answer: str
    grounded: bool
    grounding_score: float   # 0.0 = fully hallucinated, 1.0 = fully grounded
    abstain: bool            # True if model should say "I don't know"
    retrieved_chunks: list[RetrievedChunk]
    reasoning: str

    @property
    def groundedness_score(self) -> float:
        return self.grounding_score

    def to_dict(self) -> dict[str, Any]:
        return {
            "answer": self.answer,
            "grounded": self.grounded,
            "grounding_score": self.grounding_score,
            "groundedness_score": self.grounding_score,
            "abstain": self.abstain,
            "reasoning": self.reasoning,
            "retrieved_chunks": [
                {"doc_id": c.doc_id, "text": c.text, "source": c.source, "score": c.score}
                for c in self.retrieved_chunks
            ],
        }


class RAGGroundingEngine:
    """
    Lightweight RAG engine. No external dependencies — pure Python.
    Suitable for KaveriAI's free-tier deployment (Kaggle T4, no vector DB).
    """

    def __init__(self, embedding_dim: int = 384):
        self.documents: dict[str, Document] = {}
        self.embedding_dim = embedding_dim
        self._index_built = False
        self._doc_token_cache: dict[str, list[str]] = {}

    # ------------------------------------------------------------------ ingest
    def add_document(self, doc_id: str, text: str, source: str = "user",
                     metadata: dict[str, Any] | None = None) -> str:
        """Add a document to the knowledge base."""
        doc = Document(
            id=doc_id,
            text=text,
            source=source,
            metadata=metadata or {},
            tokens=_tokenize(text),
        )
        self.documents[doc_id] = doc
        self._doc_token_cache[doc_id] = doc.tokens
        self._index_built = False
        return doc_id

    def add_documents(self, docs: list[dict[str, Any]]) -> list[str]:
        ids = []
        for d in docs:
            ids.append(self.add_document(
                doc_id=d.get("id", hashlib.sha256(d["text"].encode()).hexdigest()[:12]),
                text=d["text"],
                source=d.get("source", "user"),
                metadata=d.get("metadata", {}),
            ))
        return ids

    # ---------------------------------------------------------------- retrieve
    def _build_index(self) -> None:
        self._index_built = True

    def retrieve(self, query: str, top_k: int = 5,
                 min_score: float = 0.05) -> list[RetrievedChunk]:
        """Retrieve top-k most relevant chunks for a query."""
        if not self.documents:
            return []
        if not self._index_built:
            self._build_index()

        query_tokens = _tokenize(query)
        if not query_tokens:
            return []

        scored: list[RetrievedChunk] = []
        for doc_id, doc in self.documents.items():
            score = _tfidf_score(query_tokens, doc.tokens)
            if score >= min_score:
                scored.append(RetrievedChunk(
                    doc_id=doc_id,
                    text=doc.text,
                    source=doc.source,
                    score=score,
                    metadata=doc.metadata,
                ))

        scored.sort(key=lambda c: c.score, reverse=True)
        return scored[:top_k]

    def _grounding_score(self, answer: str, chunks: list[RetrievedChunk]) -> float:
        """Fraction of answer content words that appear in retrieved context.
        Also verifies critical named entities (capitalized words, numbers).
        """
        if not chunks:
            return 0.0
        answer_tokens = set(_tokenize(answer))
        if not answer_tokens:
            return 0.0
        context_text = " ".join(c.text for c in chunks)
        context_tokens = set(_tokenize(context_text))
        
        # Check specific key entities (proper nouns / numbers, excluding common words)
        stopwords = {"The", "This", "That", "There", "Here", "What", "When", "Where", "Who", "Why", "How"}
        answer_entities = set(re.findall(r"\b[A-Z][a-z]+\b|\b\d+\b", answer)) - stopwords
        context_entities = set(re.findall(r"\b[A-Z][a-z]+\b|\b\d+\b", context_text)) - stopwords
        
        # If the answer claims entities not in context (e.g. Berlin instead of Paris), grounding fails
        if answer_entities:
            entity_overlap = len(answer_entities & context_entities) / len(answer_entities)
            if entity_overlap < 1.0:
                return 0.10 * entity_overlap

        overlap = len(answer_tokens & context_tokens)
        return overlap / len(answer_tokens)

    def ground(self, question: str, candidate_answer: str,
               top_k: int = 5, abstain_threshold: float = 0.30,
               warn_threshold: float = 0.50) -> GroundingResult:
        """
        Ground a candidate answer against retrieved context.

        Returns GroundingResult with:
          - grounded: True if grounding_score >= warn_threshold
          - abstain: True if grounding_score < abstain_threshold
            (caller should say "I don't know" instead of hallucinating)
        """
        chunks = self.retrieve(question, top_k=top_k)
        score = self._grounding_score(candidate_answer, chunks)

        grounded = score >= warn_threshold
        abstain = score < abstain_threshold

        if abstain:
            reasoning = f"Grounding score {score:.2f} below abstain threshold {abstain_threshold:.2f} — no reliable context found"
        elif grounded:
            reasoning = f"Grounding score {score:.2f} >= warn threshold {warn_threshold:.2f} — answer supported by retrieved context"
        else:
            reasoning = f"Grounding score {score:.2f} between abstain ({abstain_threshold:.2f}) and warn ({warn_threshold:.2f}) — partial grounding, verify before use"

        return GroundingResult(
            answer=candidate_answer,
            grounded=grounded,
            grounding_score=round(score, 3),
            abstain=abstain,
            retrieved_chunks=chunks,
            reasoning=reasoning,
        )

    # ------------------------------------------------------------- stats
    def stats(self) -> dict[str, Any]:
        return {
            "document_count": len(self.documents),
            "total_tokens": sum(len(d.tokens) for d in self.documents.values()),
            "index_built": self._index_built,
            "sources": list({d.source for d in self.documents.values()}),
        }


# ------------------------------------------------------------------- singleton
_default_engine: RAGGroundingEngine | None = None


def get_grounding_engine() -> RAGGroundingEngine:
    global _default_engine
    if _default_engine is None:
        _default_engine = RAGGroundingEngine()
    return _default_engine


def ground_answer(question: str, answer: str,
                  top_k: int = 5,
                  abstain_threshold: float = 0.30,
                  warn_threshold: float = 0.50) -> GroundingResult:
    """Convenience wrapper using the default engine."""
    return get_grounding_engine().ground(question, answer, top_k,
                                         abstain_threshold, warn_threshold)


def verify_groundedness(statement: str, sources: list[str]) -> GroundingResult:
    """Convenience helper to test if a statement is grounded against a list of text sources."""
    engine = RAGGroundingEngine()
    for i, s in enumerate(sources):
        engine.add_document(f"source_{i}", s, source="reference")
    return engine.ground(statement, statement)


def ingest_documents(docs: list[dict[str, Any]]) -> list[str]:
    """Convenience wrapper to ingest docs into default engine."""
    return get_grounding_engine().add_documents(docs)


if __name__ == "__main__":
    # Demo
    engine = RAGGroundingEngine()
    engine.add_document("doc1", "The capital of France is Paris. Paris is in northern France.",
                        source="geography")
    engine.add_document("doc2", "Water boils at 100 degrees Celsius at sea level.",
                        source="science")

    # Grounded answer
    r1 = engine.ground("What is the capital of France?",
                       "The capital of France is Paris.", top_k=5)
    print(f"Grounded: {r1.grounded}, score={r1.grounding_score}, abstain={r1.abstain}")
    print(f"Reasoning: {r1.reasoning}")

    # Hallucinated answer
    r2 = engine.ground("What is the capital of France?",
                       "The capital of France is Berlin.", top_k=5)
    print(f"Grounded: {r2.grounded}, score={r2.grounding_score}, abstain={r2.abstain}")
    print(f"Reasoning: {r2.reasoning}")

    # Unknown question -> should abstain
    r3 = engine.ground("Who invented quantum computing?",
                       "Albert Einstein invented quantum computing in 1905.", top_k=5)
    print(f"Grounded: {r3.grounded}, score={r3.grounding_score}, abstain={r3.abstain}")
    print(f"Reasoning: {r3.reasoning}")
