"""Knowledge retrieval interface and Phase 1 keyword-based implementation.

Keeps Policy Agent decoupled from retrieval storage so a future vector RAG
retriever can replace `KeywordPolicyRetriever` without changing agent code.
"""

from __future__ import annotations

import logging
import re
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass
from typing import Any

from django.db import DatabaseError

from orders.models import KnowledgeDocument

LOGGER = logging.getLogger("supportdesk.agent")

VALID_CATEGORIES: frozenset[str] = frozenset(
    choice.value for choice in KnowledgeDocument.Category
)

_STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "about",
        "an",
        "and",
        "are",
        "be",
        "can",
        "do",
        "does",
        "for",
        "get",
        "have",
        "how",
        "i",
        "in",
        "is",
        "it",
        "me",
        "my",
        "of",
        "on",
        "or",
        "please",
        "tell",
        "that",
        "the",
        "this",
        "to",
        "what",
        "when",
        "where",
        "will",
        "with",
        "you",
        "your",
    }
)


@dataclass(slots=True)
class PolicyHit:
    """Structured document match returned by a knowledge retriever."""

    id: int
    title: str
    category: str
    category_label: str
    visibility: str
    version: str
    content_preview: str
    score: int
    citation: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _tokenize(text: str) -> set[str]:
    """Extract normalized non-stopword alphanumeric tokens from text."""
    raw_tokens = re.findall(r"[a-z0-9]+", (text or "").lower())
    return {tok for tok in raw_tokens if len(tok) > 1 and tok not in _STOPWORDS}


def format_citation(title: str, category_label: str, version: str) -> str:
    """Format the canonical citation string: `Title · Category · vX`."""
    return f"{title} · {category_label} · v{version}"


class BaseKnowledgeRetriever(ABC):
    """Abstract interface for retrieving permitted knowledge documents."""

    @abstractmethod
    def retrieve(
        self,
        query: str,
        category: str | None = None,
        is_staff: bool = False,
        limit: int = 3,
    ) -> list[PolicyHit]:
        """Return up to `limit` relevant indexed documents permitted for the role."""


class KeywordPolicyRetriever(BaseKnowledgeRetriever):
    """Phase 1 retriever using PostgreSQL `KnowledgeDocument` and keyword overlap."""

    def retrieve(
        self,
        query: str,
        category: str | None = None,
        is_staff: bool = False,
        limit: int = 3,
    ) -> list[PolicyHit]:
        if limit <= 0:
            return []

        allowed_visibility = [KnowledgeDocument.Visibility.CUSTOMER]
        if is_staff:
            allowed_visibility.append(KnowledgeDocument.Visibility.STAFF)

        normalized_category = (category or "").strip().lower() or None
        if normalized_category is not None and normalized_category not in VALID_CATEGORIES:
            return []

        try:
            qs = KnowledgeDocument.objects.filter(
                status=KnowledgeDocument.Status.INDEXED,
                visibility__in=allowed_visibility,
            )
            if normalized_category is not None:
                qs = qs.filter(category=normalized_category)
            docs = list(qs)
        except DatabaseError:
            LOGGER.exception("Database error while retrieving knowledge documents.")
            return []

        query_tokens = _tokenize(query)
        scored: list[tuple[int, float, str, PolicyHit]] = []

        for doc in docs:
            title_tokens = _tokenize(doc.title)
            preview_tokens = _tokenize(doc.content_preview)
            category_tokens = _tokenize(f"{doc.category} {doc.get_category_display()}")

            if query_tokens:
                title_overlap = len(query_tokens & title_tokens)
                preview_overlap = len(query_tokens & preview_tokens)
                category_overlap = len(query_tokens & category_tokens)
                score = (title_overlap * 2) + preview_overlap + category_overlap
                if score <= 0:
                    continue
            elif normalized_category is not None:
                score = 0
            else:
                continue

            cat_label = doc.get_category_display()
            hit = PolicyHit(
                id=doc.pk,
                title=doc.title,
                category=doc.category,
                category_label=cat_label,
                visibility=doc.visibility,
                version=doc.version,
                content_preview=doc.content_preview,
                score=score,
                citation=format_citation(doc.title, cat_label, doc.version),
            )
            updated_ts = doc.updated_at.timestamp() if doc.updated_at else 0.0
            scored.append((score, updated_ts, doc.title.lower(), hit))

        scored.sort(key=lambda item: (-item[0], -item[1], item[2]))
        return [item[3] for item in scored[:limit]]
