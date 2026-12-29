"""In-memory, thread-safe agent execution logging with redaction and truncation.

No database tables are created for agent logs in Phase 1.
"""

from __future__ import annotations

import logging
import re
import threading
from abc import ABC, abstractmethod
from collections import deque
from copy import deepcopy
from typing import Any

from .types import AgentEvent, AgentRunRecord

LOGGER_NAME = "supportdesk.agent"
DEFAULT_MAXLEN = 200
MAX_MESSAGE_LENGTH = 400
MAX_REPLY_PREVIEW_LENGTH = 240
REDACTED = "[REDACTED]"

_SENSITIVE_KEY_TOKENS = (
    "password",
    "passwd",
    "pwd",
    "csrf",
    "session",
    "cookie",
    "authorization",
    "api_key",
    "apikey",
    "secret",
    "token",
)

_SENSITIVE_TEXT_PATTERNS = (
    re.compile(
        r"(?i)\b(password|passwd|pwd|csrfmiddlewaretoken|csrf_token|sessionid|session_id|api_key|apikey|secret|access_token|refresh_token|token)\s*([:=])\s*([^\s,;'\"]+)"
    ),
    re.compile(r"(?i)\b(bearer)\s+([A-Za-z0-9\-._~+/]+=*)"),
)


def _is_sensitive_key(key: str) -> bool:
    normalized = key.lower().replace("-", "_")
    return any(tok in normalized for tok in _SENSITIVE_KEY_TOKENS)


def redact_text(value: str) -> str:
    """Mask common inline secrets in log text."""
    text = value or ""
    for idx, pattern in enumerate(_SENSITIVE_TEXT_PATTERNS):
        if idx == 0:
            text = pattern.sub(rf"\1\2{REDACTED}", text)
        else:
            text = pattern.sub(rf"\1 {REDACTED}", text)
    return text


def redact_value(value: Any) -> Any:
    """Recursively redact sensitive keys and inline secrets inside log payloads."""
    if isinstance(value, str):
        return redact_text(value)
    if isinstance(value, dict):
        return {
            k: (REDACTED if isinstance(k, str) and _is_sensitive_key(k) else redact_value(v))
            for k, v in value.items()
        }
    if isinstance(value, list):
        return [redact_value(item) for item in value]
    if isinstance(value, tuple):
        return tuple(redact_value(item) for item in value)
    return value


def truncate_text(value: str, max_length: int) -> str:
    """Truncate text to `max_length` characters."""
    if max_length <= 0:
        return ""
    if len(value) <= max_length:
        return value
    if max_length <= 3:
        return value[:max_length]
    return value[: max_length - 3] + "..."


def sanitize_run_record(record: AgentRunRecord) -> AgentRunRecord:
    """Return a redacted, length-bounded copy of an AgentRunRecord."""
    return AgentRunRecord(
        run_id=record.run_id,
        created_at=record.created_at,
        actor_email=redact_text(record.actor_email),
        actor_name=redact_text(record.actor_name),
        actor_role=record.actor_role,
        planner_name=record.planner_name,
        conversation_id=record.conversation_id,
        message=truncate_text(redact_text(record.message), MAX_MESSAGE_LENGTH),
        intent=record.intent,
        agents_invoked=list(record.agents_invoked),
        status=record.status,
        total_duration_ms=record.total_duration_ms,
        steps=redact_value(deepcopy(record.steps)),
        guardrail_flags=list(record.guardrail_flags),
        citation=redact_text(record.citation),
        reply_preview=truncate_text(redact_text(record.reply_preview), MAX_REPLY_PREVIEW_LENGTH),
    )


class AgentLogStore(ABC):
    """Abstract storage interface for agent execution run records."""

    @abstractmethod
    def append(self, record: AgentRunRecord) -> None:
        """Store a run record."""

    @abstractmethod
    def list_recent(
        self,
        *,
        limit: int = DEFAULT_MAXLEN,
        search: str = "",
        status: str = "",
        role: str = "",
        subagent: str = "",
    ) -> list[AgentRunRecord]:
        """Return matching run records ordered newest-first."""

    @abstractmethod
    def get(self, run_id: str) -> AgentRunRecord | None:
        """Return a single run record by `run_id`, or None if missing."""

    @abstractmethod
    def clear(self) -> None:
        """Remove all stored run records."""


class InMemoryAgentLogStore(AgentLogStore):
    """Thread-safe ring buffer backed by `collections.deque(maxlen=200)`."""

    def __init__(self, maxlen: int = DEFAULT_MAXLEN) -> None:
        if maxlen <= 0:
            raise ValueError("maxlen must be greater than zero.")
        self._records: deque[AgentRunRecord] = deque(maxlen=maxlen)
        self._lock = threading.Lock()

    @property
    def maxlen(self) -> int:
        return self._records.maxlen or DEFAULT_MAXLEN

    def __len__(self) -> int:
        with self._lock:
            return len(self._records)

    def append(self, record: AgentRunRecord) -> None:
        safe_record = sanitize_run_record(record)
        with self._lock:
            self._records.append(safe_record)

    def list_recent(
        self,
        *,
        limit: int = DEFAULT_MAXLEN,
        search: str = "",
        status: str = "",
        role: str = "",
        subagent: str = "",
    ) -> list[AgentRunRecord]:
        query = (search or "").strip().lower()
        status_filter = (status or "").strip().lower()
        role_filter = (role or "").strip().lower()
        subagent_filter = (subagent or "").strip().lower()

        with self._lock:
            snapshot = list(reversed(self._records))

        results: list[AgentRunRecord] = []
        for rec in snapshot:
            if status_filter and rec.status.lower() != status_filter:
                continue
            if role_filter and rec.actor_role.lower() != role_filter:
                continue
            if subagent_filter and not any(
                a.lower() == subagent_filter for a in rec.agents_invoked
            ):
                continue
            if query:
                haystack = " ".join(
                    [
                        rec.run_id,
                        rec.actor_email,
                        rec.actor_name,
                        rec.message,
                        rec.intent,
                        rec.citation,
                        rec.reply_preview,
                    ]
                ).lower()
                if query not in haystack:
                    continue
            results.append(rec)
            if len(results) >= limit:
                break
        return results

    def get(self, run_id: str) -> AgentRunRecord | None:
        with self._lock:
            for rec in reversed(self._records):
                if rec.run_id == run_id:
                    return rec
        return None

    def clear(self) -> None:
        with self._lock:
            self._records.clear()


class AgentLogger:
    """Records sanitized agent run records to an AgentLogStore and console logger."""

    def __init__(
        self,
        store: AgentLogStore | None = None,
        logger: logging.Logger | None = None,
    ) -> None:
        self._store = store if store is not None else InMemoryAgentLogStore()
        self._logger = logger if logger is not None else logging.getLogger(LOGGER_NAME)

    @property
    def store(self) -> AgentLogStore:
        return self._store

    def record(self, run: AgentRunRecord) -> AgentRunRecord:
        safe = sanitize_run_record(run)
        self._store.append(safe)
        level = logging.ERROR if safe.status == "error" else logging.INFO
        self._logger.log(
            level,
            "run_id=%s actor=%s role=%s intent=%s agents=%s status=%s duration_ms=%d flags=%s",
            safe.run_id,
            safe.actor_email or "anonymous",
            safe.actor_role,
            safe.intent or "unknown",
            ",".join(safe.agents_invoked) or "none",
            safe.status,
            safe.total_duration_ms,
            ",".join(safe.guardrail_flags) or "none",
        )
        return safe

    def log_event(self, event: AgentEvent, run_id: str = "") -> None:
        safe_data = redact_value(event.data)
        self._logger.debug(
            "run_id=%s event=%s staff_only=%s data=%s",
            run_id or "-",
            event.event,
            event.staff_only,
            safe_data,
        )


_STORE_LOCK = threading.RLock()
_DEFAULT_STORE: InMemoryAgentLogStore | None = None
_DEFAULT_LOGGER: AgentLogger | None = None


def get_agent_log_store() -> InMemoryAgentLogStore:
    """Return the process-wide thread-safe in-memory agent log store."""
    global _DEFAULT_STORE
    if _DEFAULT_STORE is None:
        with _STORE_LOCK:
            if _DEFAULT_STORE is None:
                _DEFAULT_STORE = InMemoryAgentLogStore(maxlen=DEFAULT_MAXLEN)
    return _DEFAULT_STORE


def get_agent_logger() -> AgentLogger:
    """Return the process-wide AgentLogger backed by the default store."""
    global _DEFAULT_LOGGER
    if _DEFAULT_LOGGER is None:
        with _STORE_LOCK:
            if _DEFAULT_LOGGER is None:
                _DEFAULT_LOGGER = AgentLogger(store=get_agent_log_store())
    return _DEFAULT_LOGGER
