# SupportDesk Agent Architecture

This document defines the architecture, data models, subagent responsibilities, security boundaries, and phased roadmap for the SupportDesk AI Agent platform (Django 6.1 + PostgreSQL 17).

---

## 1. Phased Delivery Roadmap

| Phase | Scope | Status |
|---|---|---|
| **Phase 1** | 3-Agent Router (`Order & Account`, `Refund & Resolution`, `Policy & Knowledge`) + PostgreSQL `Conversation` & `Message` history + In-Memory Agent Logging + Staff `/agent-logs/` Support Dashboard + Confirmation Gate | **Next to implement** |
| **Phase 2** | Role-aware **SSE Streaming** (`text/event-stream`) using the existing `on_event()` hook | Planned |
| **Phase 3** | Swappable **Event Queue** backend (Redis / Celery / PostgreSQL — TBD) decoupling execution from SSE streaming | Planned |

---

## 2. High-Level System Architecture

```mermaid
flowchart TB
    subgraph Client["Presentation Layer"]
        CUI["Customer Portal (/chat/)<br/>Persistent Thread · Friendly Progress · Confirm Cards"]
        SUI["Staff Workspace (/chat/ + /agent-logs/)<br/>Inline Lifecycle Trace · Agent Logs Dashboard"]
    end

    subgraph HTTP["Django HTTP Layer (orders/views.py)"]
        CHAT_VIEW["GET /chat/<br/>Loads active Conversation"]
        CHAT_API["POST /api/chat/<br/>Saves Messages · Runs Agent"]
        NEW_CHAT["POST /api/chat/new/<br/>Creates new Conversation"]
        LOGS_VIEW["GET /agent-logs/<br/>Staff Only Dashboard"]
        SSE_VIEW["Phase 2: GET /api/agent/stream/<job_id>/"]
    end

    subgraph Runtime["Agent Runtime (orders/agent/)"]
        RUNNER["runner.py<br/>6-Stage Lifecycle · Timing · Confirmation Gate"]
        ROUTER["router.py<br/>Intent Detection & Subagent Dispatch"]
        subgraph Agents["Main 3 Subagents"]
            A1["Order & Account Agent"]
            A2["Refund & Resolution Agent"]
            A3["Policy & Knowledge Agent"]
        end
        TOOLS["tools.py<br/>8 Role-Scoped Internal Tools"]
        RET["retriever.py<br/>BaseKnowledgeRetriever (Keyword v1 -> Vector RAG later)"]
        LOGGER["logger.py<br/>AgentLogger + InMemoryAgentLogStore"]
        HOOK["on_event(AgentEvent) Callback Hook"]
    end

    subgraph Data["Storage Layer"]
        PG[("PostgreSQL 17<br/>Order · RefundRequest · Product · KnowledgeDocument<br/>NEW: Conversation · Message")]
        MEM[("In-Memory Ring Buffer<br/>(Last 200 Runs, Thread-Safe)")]
        CONSOLE[("Structured Console Log<br/>logger: supportdesk.agent")]
    end

    subgraph Future["Phase 3: Future Broker"]
        Q["EventQueue ABC<br/>(Redis / Celery / Postgres)"]
    end

    CUI & SUI --> CHAT_VIEW & CHAT_API & NEW_CHAT
    SUI --> LOGS_VIEW
    CHAT_VIEW & CHAT_API & NEW_CHAT --> PG
    CHAT_API --> RUNNER
    RUNNER --> ROUTER
    ROUTER --> A1 & A2 & A3
    A1 & A2 --> TOOLS
    A3 --> RET
    TOOLS & RET --> PG
    RUNNER --> HOOK
    HOOK --> LOGGER
    HOOK -. Phase 2 .-> SSE_VIEW
    HOOK -. Phase 3 .-> Q
    LOGGER --> MEM & CONSOLE
    LOGS_VIEW --> MEM
```

---

## 3. Proposed Package Structure

Strict downward dependency flow (no circular imports; agents/tools never touch HTTP `request` objects):

```text
orders/agent/
├── __init__.py            # Exports run_agent, get_agent_logger, get_agent_log_store
├── types.py               # Dataclasses: AgentContext, ToolCall, ToolResult, PendingConfirmation, AgentEvent, AgentRunRecord, AgentResponse
├── logger.py              # AgentLogStore ABC, InMemoryAgentLogStore(maxlen=200), AgentLogger
├── retriever.py           # BaseKnowledgeRetriever ABC, KeywordPolicyRetriever (future: VectorRAGRetriever)
├── tools.py               # 8 role-scoped ORM tools + TOOL_REGISTRY
├── agents/
│   ├── __init__.py
│   ├── base.py            # BaseSubagent ABC + shared AgentResult type
│   ├── order_agent.py     # Order & Account Agent
│   ├── refund_agent.py    # Refund & Resolution Agent
│   └── policy_agent.py    # Policy & Knowledge Agent (uses retriever.py)
├── router.py              # Classifies intent & dispatches to 1+ subagents (handles confirm_action directly)
└── runner.py              # Orchestrates context, routing, tool execution, confirmation gate, logging & on_event()
```

---

## 4. The Main 3 Subagents & What Each Implements

### Router / Orchestrator (`router.py` + `runner.py`)
- Hydrates `AgentContext` automatically from `request.user` (never requires users to provide their email or order ID).
- Loads the sliding memory window (last **8 messages** + `focused_order_number`) from PostgreSQL.
- Classifies intent (`track_order`, `cancel_order`, `refund_history`, `request_refund`, `policy_question`, `account_summary`, `product_lookup`, `fallback_help`).
- Dispatches to one or more subagents (e.g., *"Can I get a refund on ORD-ALICE001 and how long does it take?"* routes to both **Refund & Resolution** and **Policy & Knowledge**).
- Merges outputs into a single reply, structured card, citation, and follow-up actions.
- Emits every lifecycle event via `on_event()` and writes a complete `AgentRunRecord` to `AgentLogger`.

### Subagent 1: Order & Account Agent (`orders/agent/agents/order_agent.py`)
- **Owns:** Orders, delivery status, arrival ETAs, customer account summaries, product/stock lookups, and order cancellations.
- **Tools used:**
  - `get_customer_profile` *(read)*
  - `list_customer_orders` *(read)*
  - `get_order_details` *(read)*
  - `list_products` *(read)*
  - `cancel_order` *(write — requires confirmation)*
- **What it must implement:**
  1. Proactively look up the logged-in customer's orders even when no `ORD-XXXX` ID is provided.
  2. Resolve follow-up references (*"when does it arrive?"*, *"cancel it"*) using `ctx.focused_order_number` and recent `history`.
  3. Build structured `order` timeline cards and `account` stat cards.
  4. Handle product name/SKU price and stock queries.
  5. Disambiguate cancellations when multiple active orders exist (return quick-action chips instead of guessing).
  6. Emit `PendingConfirmation` for `cancel_order` when `confirm_action` is absent; re-validate live DB status and ownership on confirm.
- **Guardrails:** Customers are strictly scoped to `customer_email__iexact=ctx.email`. Cross-account probes return `not_found_or_denied` and add `cross_account_blocked` to `guardrail_flags`.

### Subagent 2: Refund & Resolution Agent (`orders/agent/agents/refund_agent.py`)
- **Owns:** Refund history, specific ticket lookups (`REF-XXXX`), eligibility checks, and new refund request submissions.
- **Tools used:**
  - `get_refund_history` *(read)*
  - `get_order_details` *(read)*
  - `create_refund_request` *(write — requires confirmation)*
- **What it must implement:**
  1. List refund requests and current statuses (`Pending`, `Under Review`, `Approved`, `Processed`, `Rejected`).
  2. Look up specific `REF-XXXX` tickets and show linked order context.
  3. Validate new refund requests (`0 < refund_amount <= order.total_amount`, runs `full_clean()` before saving).
  4. Emit `PendingConfirmation` for `create_refund_request` before inserting into PostgreSQL.
  5. Return internal `agent_notes` **only** when `ctx.is_staff` is `True` (always stripped for customers).
- **Guardrails:** Customers cannot approve, reject, or inspect another customer's refund requests.

### Subagent 3: Policy & Knowledge Agent (`orders/agent/agents/policy_agent.py`)
- **Owns:** Store policies, return rules, shipping timelines, cancellation guidelines, and internal support SOPs.
- **Retriever interface (`orders/agent/retriever.py`):**
  - `BaseKnowledgeRetriever.retrieve(query, category, is_staff, limit=3) -> list[PolicyHit]`
  - **Phase 1 implementation:** `KeywordPolicyRetriever` — queries `KnowledgeDocument` in PostgreSQL using category mapping + keyword overlap across `title` and `content_preview`.
  - **Future RAG upgrade:** `VectorRAGRetriever` — plug in embeddings + vector store (pgvector / Qdrant / Chroma) with zero changes to `policy_agent.py`, citations, or UI.
- **What it must implement:**
  1. Map questions to document categories (`refunds`, `shipping`, `cancellations`, `products`, `internal`).
  2. Retrieve only `status="indexed"` documents.
  3. Attach exact source citation (`Title · Category · vX`) on every grounded answer.
  4. Reply honestly when no indexed document matches (never invent or guess policy terms).
- **Guardrails:**
  - Customers **only** see `visibility="customer_visible"` + `status="indexed"`.
  - Staff can also query `visibility="staff_only"` + `status="indexed"`.
  - `Processing`, `Failed`, and `Archived` documents are never returned.

---

## 5. Data Models

### Existing PostgreSQL Models (Reused As-Is)
- `User` *(Django built-in auth)*
- `Product`
- `Order`
- `RefundRequest`
- `KnowledgeDocument`

### New Phase 1 PostgreSQL Models (`orders/models.py` — 1 Migration)
- **`Conversation`**
  - `user` (FK to `AUTH_USER_MODEL`, cascade delete)
  - `title` (`CharField(120)`, auto-set from first user message)
  - `focused_order` (FK to `Order`, nullable, `SET_NULL`)
  - `status` (`open` | `resolved`)
  - `created_at`, `updated_at`
- **`Message`**
  - `conversation` (FK to `Conversation`, cascade delete)
  - `role` (`user` | `assistant`)
  - `content` (`TextField`)
  - `card_payload` (`JSONField`, nullable)
  - `actions_payload` (`JSONField`, default list)
  - `confirmation_payload` (`JSONField`, nullable)
  - `citation` (`CharField(240)`, blank)
  - `run_id` (`CharField(40)`, blank, indexed — links to in-memory `AgentRunRecord`)
  - `created_at`

### Phase 1 In-Memory Dataclasses (`orders/agent/types.py`)
- `AgentContext` — `user_id`, `username`, `display_name`, `email`, `is_staff`, `conversation_id`, `focused_order_number`, `history` (last 8 messages).
- `ToolCall` — `id`, `name`, `args`, `is_write`, `friendly_status`.
- `ToolResult` — `tool_call_id`, `name`, `ok`, `duration_ms`, `summary`, `data`, `error_code`.
- `PendingConfirmation` — `action_id`, `tool_name`, `args`, `title`, `description`, `confirm_label`, `cancel_label`, `tone`.
- `AgentEvent` — `event`, `data`, `staff_only`, `timestamp`.
- `AgentRunRecord` — `run_id`, `created_at`, `actor_email`, `actor_name`, `actor_role`, `planner_name`, `conversation_id`, `message`, `intent`, `agents_invoked[]`, `status`, `total_duration_ms`, `steps[]`, `guardrail_flags[]`, `citation`, `reply_preview`.
- `AgentResponse` — `run_id`, `conversation_id`, `reply`, `intent`, `agents_invoked[]`, `status`, `card`, `citation`, `actions`, `confirmation_required`, `context`, `focused_order_number`, `trace` *(staff-only)*.

---

## 6. Security & Permission Matrix

Authorization is enforced **inside every tool and retriever**, never trusted to the prompt or conversation history.

| Tool / Resource | Type | Customer Access | Staff Access |
|---|---|---|---|
| `get_customer_profile` | Read | Own account only | Own or queried customer |
| `list_customer_orders` | Read | Own email only | All orders (or filtered) |
| `get_order_details` | Read | Own order only | Any order |
| `get_refund_history` | Read | Own refunds (**no** `agent_notes`) | All/filtered (with `agent_notes`) |
| `search_knowledge_base` | Read | `customer_visible` + `indexed` | All `indexed` (incl. `staff_only`) |
| `list_products` | Read | Public catalog | Public catalog |
| `cancel_order` | Write (Confirm) | Own cancellable order | Any cancellable order |
| `create_refund_request` | Write (Confirm) | Own order, `0 < amt <= total` | Any order, `0 < amt <= total` |
| `Conversation` / `Message` | Session | Own threads only | Own threads only |
| `trace` JSON & `/agent-logs/` | Observability | **Blocked / stripped** | Allowed |

---

## 7. Write-Action Confirmation Flow

```mermaid
stateDiagram-v2
    [*] --> ReadOnly: Normal user message
    ReadOnly --> NeedsConfirmation: Subagent proposes write tool
    NeedsConfirmation --> Confirmed: User clicks Confirm (sends confirm_action)
    NeedsConfirmation --> Dismissed: User clicks Keep / Dismiss
    Confirmed --> Revalidated: Tool re-fetches live DB row & checks ownership
    Revalidated --> Executed: Still valid -> commit DB change
    Revalidated --> Rejected: Stale/ineligible -> explain safely
```

---

## 8. Agent Logging & Staff Support Dashboard (`/agent-logs/`)

- **Storage:** Thread-safe `InMemoryAgentLogStore` (`collections.deque(maxlen=200)` with `threading.Lock`) — zero extra DB tables in Phase 1.
- **Console logger:** `logging.getLogger("supportdesk.agent")` configured in `config/settings.py`.
- **Redaction:** Never logs passwords, CSRF tokens, session IDs, or API keys; caps `message` at 400 chars and `reply_preview` at 240 chars.
- **Dashboard KPIs:**
  1. **Total Runs**
  2. **Tool Calls Executed** (with avg calls/run)
  3. **Avg Latency (ms)**
  4. **Attention Needed** (`awaiting_confirmation` + `denied` + `error` + runs with `guardrail_flags`)
- **Controls:** Search (user, message, intent, order ID), filter by Status, Role, and Subagent (`order_agent`, `refund_agent`, `policy_agent`).
- **Trace Drawer:** Click any run to inspect the step timeline (`context_loaded` → `routed_to` → `tool_call` → `tool_result(ms)` → `guardrail_flags` → `citation` → `reply_preview`).

---

## 9. Phase 2 (SSE) & Phase 3 (Event Queue) Extension Points

| Layer | Phase 1 (Now) | Phase 2 (SSE Streaming) | Phase 3 (Event Queue) |
|---|---|---|---|
| `runner.py` | Accepts `on_event=None`, runs synchronously | Emits role-filtered events via `on_event` | Runs inside worker, publishes events to queue |
| `views.py` | `POST /api/chat/` returns JSON | Adds `GET /api/agent/stream/<job_id>/` | Subscribes SSE stream to queue backend |
| `agent_chat.html` | `fetch('/api/chat/')` | `EventSource('/api/agent/stream/...')` | No change needed after Phase 2 |
| `retriever.py` | `KeywordPolicyRetriever` | Same | Swap to `VectorRAGRetriever` when RAG pipeline is ready |

---

## 10. Notes Before Implementation

- Current `chat_api` in `orders/views.py` will be refactored to delegate to `orders.agent.runner.run_agent(...)`.
- Confirm or adjust any subagent responsibility above before implementation begins.
