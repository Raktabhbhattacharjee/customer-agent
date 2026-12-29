# SupportDesk – Agent Implementation Specification

**Document:** AGENT_IMPLEMENTATION.md  
**Project:** SupportDesk  
**Implementation Phase:** Phase 1  
**Backend:** Django 6.1  
**Database:** PostgreSQL 17  
**Status:** Implementation specification

---

# 1. Purpose of This Document

This document defines how to implement the AI agent system for SupportDesk.

The objective is to translate the existing technical architecture into concrete implementation responsibilities, behaviours, interfaces, and execution rules.

The system consists of:

- One primary orchestration system (Runner + Router).
- Three specialized subagents.
- A shared internal tool layer.
- A knowledge retrieval layer.
- A conversation and message persistence system.
- An agent execution logging system.
- A confirmation mechanism for write operations.

The primary agent coordinates the work, while specialized subagents handle specific customer support domains.

**Important:** This document does not introduce a new architecture. The existing `ARCHITECTURE.md` remains the architectural source of truth.

# 2. Implementation Scope

## 2.1 Phase 1 – Current Implementation

Implement the following:

1. Primary agent orchestration using Runner and Router.
2. Order & Account Agent.
3. Refund & Resolution Agent.
4. Policy & Knowledge Agent.
5. Shared tool registry and role-scoped database tools.
6. Keyword-based knowledge retrieval.
7. PostgreSQL Conversation and Message persistence.
8. Confirmation Gate for write operations.
9. In-memory agent execution logging.
10. Staff-only Agent Logs Dashboard.
11. Integration with the existing Django chat API.

## 2.2 Explicitly Out of Scope

Do not implement the following during Phase 1:

- Server-Sent Events (SSE) streaming.
- Redis or Celery task queues.
- Asynchronous agent execution infrastructure.
- Vector database or embedding-based retrieval.
- A complete document ingestion and embedding pipeline.
- A separate microservice for agent execution.

These belong to future phases.

# 3. Overall Agent Responsibilities

The system must follow a centralized orchestration model.

The primary agent is responsible for understanding the incoming request, selecting the appropriate subagent, coordinating execution, and producing the final response.

Subagents are responsible for handling their assigned domains.

## 3.1 Primary Agent – Runner and Router

The primary agent is implemented through two components:

**Runner (`runner.py`)**

Responsible for:

- Managing the complete agent execution lifecycle.
- Loading conversation context.
- Calling the Router.
- Coordinating subagent execution.
- Managing tool execution.
- Enforcing the Confirmation Gate.
- Combining subagent results.
- Persisting messages.
- Recording execution logs.
- Emitting lifecycle events through `on_event()`.

**Router (`router.py`)**

Responsible for:

- Understanding the user's request.
- Identifying the appropriate intent.
- Selecting one or more subagents.
- Dispatching requests to the selected subagents.
- Handling confirmation-related requests.
- Returning structured subagent results to the Runner.

The Router should support multiple subagents for requests involving multiple domains.

Example:

User: "Can I get a refund for my order, and how long will it take?"

Expected routing:

1. Refund & Resolution Agent checks refund eligibility.
2. Policy & Knowledge Agent retrieves the relevant refund policy.
3. Runner combines both results into one response.

The Router must not directly perform database operations. Database operations must go through the shared tool layer.

# 4. Agent Execution Lifecycle

The Runner must coordinate execution through six logical stages.

## Stage 1 – Context Loading

- Receive the authenticated user's context from the Django HTTP boundary.
- Load the relevant conversation.
- Load the latest eight messages.
- Load the focused order reference.
- Construct the `AgentContext`.

The agent system must never require customers to provide their email address or other account-identifying information that is already available through authentication.

## Stage 2 – Intent Detection and Routing

- Pass the user message and conversation context to the Router.
- Identify the appropriate intent.
- Select one or more subagents.
- Record the routing decision.

Supported intents:

- `track_order`
- `cancel_order`
- `refund_history`
- `request_refund`
- `policy_question`
- `account_summary`
- `product_lookup`
- `fallback_help`

## Stage 3 – Subagent Execution

- Dispatch the request to the selected subagent or subagents.
- Provide the required `AgentContext`.
- Allow each subagent to determine which tools or retrieval operations are necessary.
- Collect structured results.

Subagents must not access Django HTTP request objects.

## Stage 4 – Tool Execution and Guardrails

- Validate proposed tool calls.
- Execute permitted read-only operations.
- Apply role and ownership checks inside each tool.
- Identify proposed write operations.
- Send write operations through the Confirmation Gate.

No write operation may be executed solely because an LLM or subagent requested it.

## Stage 5 – Confirmation and Result Aggregation

- If confirmation is required, return a pending confirmation response without executing the write.
- If confirmation is received, revalidate the stored action and execute it only if still valid.
- Collect the results from all selected subagents.
- Combine them into one coherent response.

## Stage 6 – Persistence and Logging

- Save the assistant response.
- Save any structured card, actions, citation, or confirmation payload.
- Update the conversation's focused order when appropriate.
- Record the final execution status.
- Store the AgentRunRecord.
- Emit the final lifecycle events.

The Runner must support the `on_event=None` callback interface from Phase 1.

# 5. Subagent Implementation

## 5.1 Order & Account Agent

**File:** `orders/agent/agents/order_agent.py`

### Responsibility

This agent handles all order-related and customer account-related operations.

It owns:

- Customer profiles.
- Customer account summaries.
- Order history.
- Order details.
- Delivery status and available ETA information.
- Order cancellations.
- Product information and stock lookups.

### Available Tools

| Tool | Operation |
|---|---|
| `get_customer_profile` | Read |
| `list_customer_orders` | Read |
| `get_order_details` | Read |
| `list_products` | Read |
| `cancel_order` | Write – Confirmation required |

### Expected Behaviour

**A. Order Tracking**

When a customer asks about an order:

1. Identify the order number from the message or conversation context.
2. If no order number is supplied, retrieve the customer's orders.
3. Identify the relevant order.
4. Retrieve its current details.
5. Return an understandable order status and available delivery information.

**B. Follow-up Questions**

The agent must understand contextual references such as:

- "When will it arrive?"
- "Can I cancel it?"
- "What is its current status?"

Use `ctx.focused_order_number` and recent conversation history to resolve references.

Never guess which order the customer means when multiple possibilities exist.

**C. Account Summary**

Use customer profile and order tools to construct account summaries.

Support information such as:

- Total orders.
- Active orders.
- Total spent.
- Refund requests.

**D. Product Lookup**

Support searches using:

- Product names.
- Product SKUs.
- Price queries.
- Stock availability.

**E. Order Cancellation**

Before cancellation:

1. Identify the target order.
2. Verify that it belongs to the authenticated customer.
3. Check whether the order is cancellable.
4. Generate a PendingConfirmation.
5. Do not modify the database yet.

After confirmation:

1. Retrieve the order again.
2. Revalidate ownership and cancellation eligibility.
3. Execute the cancellation only if the conditions remain valid.
4. Return the updated result.

If multiple active orders could match a cancellation request, ask the customer to select the correct order.

### Security Requirements

- Customer queries must be scoped to `customer_email__iexact=ctx.email`.
- Customers must never retrieve another customer's order.
- Cross-account access attempts must return `not_found_or_denied`.
- Record `cross_account_blocked` in guardrail flags when applicable.
- Staff access must follow the role permissions defined in the architecture.

---

## 5.2 Refund & Resolution Agent

**File:** `orders/agent/agents/refund_agent.py`

### Responsibility

This agent handles refund-related customer support operations.

It owns:

- Refund history.
- Refund ticket lookups.
- Refund eligibility.
- New refund request submissions.
- Refund-related order context.

### Available Tools

| Tool | Operation |
|---|---|
| `get_refund_history` | Read |
| `get_order_details` | Read |
| `create_refund_request` | Write – Confirmation required |

### Expected Behaviour

**A. Refund History**

Retrieve the customer's refund requests and display their current status.

Supported statuses:

- Pending
- Under Review
- Approved
- Processed
- Rejected

**B. Refund Ticket Lookup**

Support specific refund ticket references such as `REF-XXXX`.

Return the relevant refund information and associated order details.

**C. Refund Eligibility**

When a customer asks whether an order is eligible for a refund:

1. Identify the order.
2. Retrieve its details.
3. Evaluate the available refund-related information.
4. Apply the existing business rules and model constraints.
5. Explain the result clearly.

Do not invent refund policies or eligibility conditions that are not supported by the existing business rules or indexed knowledge.

**D. New Refund Request**

When a customer requests a refund:

1. Identify the order.
2. Verify order ownership.
3. Validate the requested refund amount.
4. Ensure `0 < refund_amount <= order.total_amount`.
5. Run Django model validation using `full_clean()`.
6. Generate PendingConfirmation.
7. Wait for explicit confirmation.

After confirmation, retrieve the order again and repeat the necessary validation before creating the refund request.

**E. Staff Information**

Internal `agent_notes` may only be returned when `ctx.is_staff` is true.

Never expose internal refund notes to customers.

### Security Requirements

- Customers can only view their own refund requests.
- Customers cannot approve or reject refund requests.
- Customers cannot access another customer's refund information.
- Refund amounts must be validated on the backend.
- The LLM must never determine authorization.

---

## 5.3 Policy & Knowledge Agent

**File:** `orders/agent/agents/policy_agent.py`

### Responsibility

This agent handles questions involving company policies and internal knowledge documents.

It owns:

- Refund and return policies.
- Shipping and delivery guidelines.
- Cancellation policies.
- Product information documents.
- Internal staff support procedures.
- Knowledge-based customer support answers.

### Knowledge Retriever

**File:** `orders/agent/retriever.py`

Implement the following abstraction:

`BaseKnowledgeRetriever.retrieve(query, category, is_staff, limit=3) -> list[PolicyHit]`

The retriever must be replaceable without requiring changes to the Policy Agent.

### Phase 1 Retriever

Implement `KeywordPolicyRetriever`.

It must:

1. Query the existing `KnowledgeDocument` model.
2. Map user questions to appropriate document categories.
3. Search relevant document titles and `content_preview` using keyword overlap.
4. Return the most relevant indexed documents.
5. Respect document visibility and user roles.

Supported categories:

- `refunds`
- `shipping`
- `cancellations`
- `products`
- `internal`

### Expected Behaviour

**A. Policy Questions**

Examples:

- "What is the refund policy?"
- "How long does delivery take?"
- "Can I cancel an order?"
- "What is the return procedure?"

The agent should retrieve relevant knowledge documents and formulate answers based on the retrieved information.

**B. Citations**

Every answer grounded in a knowledge document must include its source.

Use the citation format:

`Title · Category · vX`

Do not fabricate document titles, categories, versions, or citations.

**C. No Matching Knowledge**

If no relevant indexed document is found:

- Clearly communicate that the available knowledge base does not contain a matching answer.
- Do not invent company policies.
- Do not present assumptions as official policy.

### Security Requirements

Customers can retrieve only:

- `visibility="customer_visible"`
- `status="indexed"`

Staff can retrieve:

- `visibility="customer_visible"`
- `visibility="staff_only"`
- `status="indexed"`

Never return documents with Processing, Failed, or Archived status.

Staff-only information must never leak into customer responses, citations, or structured payloads.

### Future Retriever Upgrade

The architecture must allow a future `VectorRAGRetriever` implementation.

The Policy Agent should depend on the retriever interface rather than the internal retrieval implementation.

Do not implement embeddings or vector search in Phase 1.

# 6. Shared Agent Foundation

## 6.1 Base Subagent

**File:** `orders/agent/agents/base.py`

Create a shared `BaseSubagent` abstraction.

It should establish a consistent interface for all three subagents.

Each subagent should:

- Have a clearly defined name or identifier.
- Receive an `AgentContext`.
- Receive the user's message and relevant execution information.
- Return a structured `AgentResult`.
- Access only its permitted tools and retriever interfaces.

Avoid duplicating common execution logic across the three agents.

The exact method signatures should be finalized after inspecting the existing codebase and selected LLM integration.

## 6.2 Shared Types

**File:** `orders/agent/types.py`

Implement the following dataclasses.

**AgentContext**

Contains:

- `user_id`
- `username`
- `display_name`
- `email`
- `is_staff`
- `conversation_id`
- `focused_order_number`
- `history`

History contains the most recent eight messages.

**ToolCall**

Contains:

- `id`
- `name`
- `args`
- `is_write`
- `friendly_status`

**ToolResult**

Contains:

- `tool_call_id`
- `name`
- `ok`
- `duration_ms`
- `summary`
- `data`
- `error_code`

**PendingConfirmation**

Contains:

- `action_id`
- `tool_name`
- `args`
- `title`
- `description`
- `confirm_label`
- `cancel_label`
- `tone`

**AgentEvent**

Contains:

- `event`
- `data`
- `staff_only`
- `timestamp`

**AgentRunRecord**

Contains:

- `run_id`
- `created_at`
- `actor_email`
- `actor_name`
- `actor_role`
- `planner_name`
- `conversation_id`
- `message`
- `intent`
- `agents_invoked`
- `status`
- `total_duration_ms`
- `steps`
- `guardrail_flags`
- `citation`
- `reply_preview`

**AgentResponse**

Contains:

- `run_id`
- `conversation_id`
- `reply`
- `intent`
- `agents_invoked`
- `status`
- `card`
- `citation`
- `actions`
- `confirmation_required`
- `context`
- `focused_order_number`
- `trace`

The `trace` field is staff-only and must never be exposed to customer-facing API responses.

# 7. Shared Tool Layer

**File:** `orders/agent/tools.py`

All database operations must be implemented through a shared internal tool layer.

The subagents must not independently duplicate database access logic.

Create a `TOOL_REGISTRY` containing the eight tools defined in the architecture.

| Tool | Description | Type |
|---|---|---|
| `get_customer_profile` | Retrieve customer profile information | Read |
| `list_customer_orders` | Retrieve customer orders | Read |
| `get_order_details` | Retrieve an individual order | Read |
| `list_products` | Retrieve product information and stock | Read |
| `cancel_order` | Cancel an eligible order | Write |
| `get_refund_history` | Retrieve refund requests | Read |
| `create_refund_request` | Create a refund request | Write |
| `search_knowledge_base` | Search permitted knowledge documents | Read |

### Tool Requirements

Every tool must:

1. Have a clear input contract.
2. Validate its input.
3. Enforce authentication and authorization rules.
4. Return structured results.
5. Handle missing records safely.
6. Handle database errors.
7. Record execution duration.
8. Avoid returning unnecessary sensitive information.

Write tools must be explicitly marked as write operations.

The tool registry must make it possible for the execution layer to distinguish read operations from write operations.

Never allow an LLM-generated tool call to bypass the registry.

# 8. Confirmation Gate

The Confirmation Gate is a critical security requirement.

It protects customer accounts and transactional data from unintended modifications.

The following operations require explicit confirmation:

- `cancel_order`
- `create_refund_request`

### Confirmation Workflow

1. The subagent identifies an operation that requires a write.
2. It creates a PendingConfirmation.
3. The Runner returns a confirmation request.
4. The frontend displays the confirmation UI.
5. The user confirms or dismisses the operation.
6. On confirmation, the backend retrieves the original pending action.
7. The backend verifies the action and its arguments.
8. The relevant tool re-fetches the database record.
9. Ownership and business eligibility are checked again.
10. The operation is executed only if all checks pass.

### Important Security Rules

- Never execute write operations before confirmation.
- Never trust client-supplied tool arguments.
- The client should identify the pending action, not redefine its arguments.
- Bind confirmation to the exact original action and arguments.
- Confirmation must not be reusable.
- Dismissal must not execute the operation.
- Revalidate the database state immediately before execution.
- Reject stale, modified, invalid, or unauthorized actions.

Use the existing `Message.confirmation_payload` and the conversation persistence design to support pending confirmations. Ensure confirmation consumption is one-time and protected against concurrent or repeated requests.

Do not introduce an independent confirmation infrastructure without first checking the existing models and proposing the necessary change.

# 9. Conversation and Message Persistence

**Location:** `orders/models.py`

Reuse the existing models:

- User
- Product
- Order
- RefundRequest
- KnowledgeDocument

Implement the two new models defined in the architecture.

## Conversation

Fields:

- `user`: ForeignKey to `AUTH_USER_MODEL`, CASCADE.
- `title`: CharField(120), generated from the first user message.
- `focused_order`: nullable ForeignKey to Order, SET_NULL.
- `status`: `open` or `resolved`.
- `created_at`
- `updated_at`

## Message

Fields:

- `conversation`: ForeignKey to Conversation, CASCADE.
- `role`: `user` or `assistant`.
- `content`: TextField.
- `card_payload`: nullable JSONField.
- `actions_payload`: JSONField, default list.
- `confirmation_payload`: nullable JSONField.
- `citation`: CharField(240), blank.
- `run_id`: CharField(40), blank, indexed.
- `created_at`

Create the required Django migration.

### Persistence Requirements

- Each conversation belongs to an authenticated user.
- Users can only access their own conversations.
- Staff users also access only their own chat conversations.
- Store user and assistant messages.
- Load the latest eight messages for agent context.
- Preserve the focused order between messages.
- Create a new conversation when requested through the new-chat endpoint.
- Do not mix messages from different conversations.

# 10. Agent Logging

**File:** `orders/agent/logger.py`

Implement:

- `AgentLogStore` abstract interface.
- `InMemoryAgentLogStore`.
- `AgentLogger`.

### Storage

Use:

- `collections.deque(maxlen=200)`
- `threading.Lock`

The log store must be thread-safe.

Do not create additional database tables for agent logs in Phase 1.

### Console Logging

Use:

`logging.getLogger("supportdesk.agent")`

Configure it through the existing Django logging configuration in `config/settings.py`.

### Redaction

Never log:

- Passwords.
- CSRF tokens.
- Session IDs.
- API keys.
- Other authentication secrets.

Limit:

- User message logging to 400 characters.
- Assistant reply previews to 240 characters.

### Agent Run Statuses

Support meaningful statuses, including:

- `success`
- `awaiting_confirmation`
- `denied`
- `error`

Record relevant guardrail flags and execution steps.

# 11. Django Integration

The agent runtime must remain independent of Django HTTP request objects.

The HTTP layer is responsible for authentication, authorization at the endpoint, and constructing the agent context.

**Integration location:** `orders/views.py`

Refactor the existing chat API to delegate execution to:

`orders.agent.runner.run_agent(...)`

The Runner should receive structured context rather than a Django request object.

### Existing and Required Endpoints

| Method | Endpoint | Responsibility |
|---|---|---|
| GET | `/chat/` | Load active conversation |
| POST | `/api/chat/` | Save message and execute agent |
| POST | `/api/chat/new/` | Create a new conversation |
| GET | `/agent-logs/` | Staff-only agent log dashboard |

The existing frontend should continue using the Phase 1 synchronous JSON response.

Preserve the existing frontend/API contract wherever possible. Inspect the current implementation before changing response fields or routes.

# 12. Agent Response Contract

The agent must return structured responses rather than plain text alone.

The response should support:

- Human-readable reply.
- Intent.
- Invoked subagents.
- Execution status.
- Structured order or account cards.
- Knowledge citations.
- Suggested follow-up actions.
- Pending confirmation information.
- Staff-only execution trace.

Use the `AgentResponse` structure as the internal response contract.

The HTTP layer must serialize the response into the existing frontend-compatible JSON format.

### Response Behaviour

**Order-related request**

Return the answer and an appropriate order card.

**Account-related request**

Return the answer and account summary card.

**Policy-related request**

Return the answer and source citation.

**Refund request requiring confirmation**

Return a confirmation payload without creating the refund.

**Multiple-subagent request**

Combine the relevant results into one coherent response.

**Unsupported request**

Return a helpful fallback response without inventing information.

Never expose internal reasoning, tool secrets, staff-only notes, or staff-only traces to customers.

# 13. Agent Lifecycle Events

The Runner must support:

`on_event(AgentEvent)`

Events should represent meaningful execution stages, including:

- `context_loaded`
- `routed_to`
- `tool_call`
- `tool_result`
- `guardrail_flags`
- `citation`
- `reply_preview`

The event callback should be optional.

When `on_event=None`, the agent must still execute normally and record its logs.

Events should be structured and suitable for future SSE integration.

Staff-only events must be filtered from customer-facing responses.

Do not implement SSE in Phase 1.

# 14. Error Handling and Reliability

The agent system must handle failures gracefully.

Examples:

- Missing order.
- Unauthorized order access.
- Invalid refund amount.
- Ineligible cancellation.
- No matching knowledge document.
- Database connection failure.
- Invalid tool arguments.
- LLM/provider failure.
- Subagent execution failure.
- Expired or already-used confirmation.

Requirements:

1. Never expose raw database exceptions to customers.
2. Return understandable error messages.
3. Record technical details in server-side logs where safe.
4. Record failed runs in the agent log store.
5. Do not execute partial or unintended write operations.
6. Ensure failed subagent execution does not expose incomplete or unauthorized data.
7. Preserve conversation consistency when an execution fails.

# 15. LLM and Agent Framework Integration

The current architecture defines the agent responsibilities and execution structure, but does not prescribe a specific LLM provider or agent framework.

Therefore:

1. Inspect `pyproject.toml`, `uv.lock`, existing environment configuration, and the current codebase.
2. Identify any existing LLM provider or SDK integration.
3. Determine whether the project already has an agent framework.
4. Do not introduce a new provider, SDK, or framework without explaining the decision.
5. Do not hard-code provider-specific logic throughout the Runner and subagents.
6. Keep the routing and subagent execution interfaces sufficiently isolated to support future changes.

Before adding dependencies, present the available options, trade-offs, and recommended implementation approach for approval.

The agent system must not pretend to have performed a database operation when no corresponding tool was executed successfully.

# 16. Staff Agent Logs Dashboard

Implement the staff-only `/agent-logs/` dashboard using the in-memory log store.

### Dashboard KPIs

1. Total Runs.
2. Tool Calls Executed, including average calls per run.
3. Average Latency (ms).
4. Attention Needed.

Attention Needed includes:

- Awaiting confirmation.
- Denied operations.
- Errors.
- Runs with guardrail flags.

### Dashboard Controls

Support:

- Search by user.
- Search by message.
- Search by intent.
- Search by order ID.
- Filter by execution status.
- Filter by role.
- Filter by subagent.

### Execution Trace

A staff member should be able to inspect a run and see its execution timeline:

`context_loaded → routed_to → tool_call → tool_result → guardrail_flags → citation → reply_preview`

Only authorized staff members may access this dashboard and its trace information.

# 17. Testing Requirements

Implement tests for the agent system before considering Phase 1 complete.

### Router Tests

- Correct intent identification.
- Correct subagent selection.
- Multiple-subagent routing.
- Fallback handling.
- Confirmation action routing.

### Order Agent Tests

- Own order lookup.
- Order tracking.
- Follow-up context resolution.
- Product lookup.
- Successful cancellation after confirmation.
- Cancellation rejection when ineligible.
- Cross-account access prevention.

### Refund Agent Tests

- Refund history.
- Refund ticket lookup.
- Refund amount validation.
- Confirmation requirement.
- Successful request creation.
- Customer cannot inspect another customer's refund.
- Staff-only notes are not exposed to customers.

### Policy Agent Tests

- Relevant document retrieval.
- Category mapping.
- Customer-visible document filtering.
- Staff-only document filtering.
- Archived and failed documents excluded.
- Correct citations.
- No-match behaviour.

### Runner Tests

- Complete execution lifecycle.
- Conversation context loading.
- Message persistence.
- Subagent coordination.
- Confirmation workflow.
- Error handling.
- Logging.
- Event callback behaviour.

### Security Tests

Test authorization independently at the tool and retriever level.

Do not rely only on prompt instructions or Router behaviour to enforce permissions.

# 18. Recommended Implementation Order

Implement the system incrementally in the following order.

**Step 1 – Existing Codebase Inspection**

Inspect:

- Django models.
- Existing views and URLs.
- Authentication and role handling.
- Existing chat implementation.
- KnowledgeDocument model.
- Existing database and configuration.
- Installed dependencies.

Identify reusable components and existing implementation gaps.

**Step 2 – Shared Foundation**

Implement:

- `types.py`
- `agents/base.py`
- `tools.py`
- `retriever.py`

**Step 3 – Specialized Subagents**

Implement:

- `order_agent.py`
- `refund_agent.py`
- `policy_agent.py`

Test each independently.

**Step 4 – Primary Agent**

Implement:

- `router.py`
- `runner.py`

Connect routing, subagent execution, tool execution, confirmation, and response aggregation.

**Step 5 – Persistence and Logging**

Implement:

- Conversation and Message models.
- Required migration.
- `logger.py`.
- Agent execution records.

**Step 6 – Django Integration**

Connect the Runner to the existing chat API and preserve the frontend response contract.

**Step 7 – Staff Dashboard**

Implement the staff-only Agent Logs Dashboard.

**Step 8 – Testing and Validation**

Run the relevant tests, validate permissions, and verify the complete Phase 1 workflow.

Do not move to the next step while critical failures remain in the current step.

# 19. Implementation Constraints

The following rules must be followed throughout implementation:

1. Do not redesign or unnecessarily restructure the existing architecture.
2. Do not create a separate `primary_agent.py`; the Runner and Router together fulfil the primary orchestration responsibilities.
3. Do not let subagents access Django HTTP request objects.
4. Do not duplicate database access logic across subagents.
5. Do not allow LLM-generated instructions to bypass backend authorization.
6. Do not execute write tools without explicit confirmation.
7. Do not expose staff-only information to customers.
8. Do not invent policies or fabricate retrieval citations.
9. Do not implement Phase 2 or Phase 3 features prematurely.
10. Reuse existing models, views, utilities, and frontend contracts wherever possible.
11. Avoid unnecessary dependencies and abstractions.
12. Keep components modular, testable, and replaceable.
13. Follow the existing project's coding conventions.

# 20. Definition of Done – Phase 1

Phase 1 is considered complete when:

- The primary Runner and Router work together.
- All three subagents are implemented.
- Each subagent uses its assigned tools.
- The eight shared tools enforce their required permissions.
- Conversation and Message persistence works.
- Context and follow-up questions work.
- Order cancellation requires confirmation.
- Refund creation requires confirmation.
- Confirmed actions are revalidated before execution.
- Keyword-based policy retrieval works.
- Customer and staff knowledge visibility is enforced.
- Citations are returned correctly.
- Agent execution logs are recorded.
- The staff-only Agent Logs Dashboard works.
- The existing Django chat endpoint successfully invokes the agent system.
- The critical tests pass.

---

# Final Implementation Principle

Build the SupportDesk agent system as a coordinated set of specialized components.

The primary agent is responsible for orchestration and coordination.

The subagents are responsible for their respective domains.

The shared tool layer is responsible for controlled access to application data and transactional operations.

The retriever is responsible for retrieving permitted knowledge.

The Runner is responsible for execution safety, confirmation, persistence, and observability.

**The goal is not simply to build three chatbots. The goal is to build one coordinated, permission-aware transactional support agent system that works reliably with the existing SupportDesk application.**