"""Primary 6-stage Agent Runner orchestrating routing, execution, confirmation, persistence & logging.

Never accesses Django HTTP `request` objects.
"""

from __future__ import annotations

import logging
import time
import uuid
from typing import Any, Callable

from django.conf import settings
from django.db import DatabaseError, transaction

from orders.models import Conversation, Message, Order

from .agents import (
    AgentResult,
    BaseSubagent,
    OrderAccountAgent,
    PolicyKnowledgeAgent,
    RefundResolutionAgent,
)
from .agents.order_agent import (
    _build_account_card,
    _build_order_card,
    _build_order_context,
)
from .llm import BaseLLMProvider, get_llm_provider
from .logger import AgentLogger, get_agent_logger
from .retriever import BaseKnowledgeRetriever, KeywordPolicyRetriever
from .router import AgentRouter, RouteDecision
from .tools import TOOL_REGISTRY, execute_tool
from .types import (
    AgentContext,
    AgentEvent,
    AgentResponse,
    AgentRunRecord,
    PendingConfirmation,
    utc_now_iso,
)

LOGGER = logging.getLogger("supportdesk.agent")
HISTORY_WINDOW_SIZE = 8

EventCallback = Callable[[AgentEvent], None]


def _default_subagents(retriever: BaseKnowledgeRetriever | None = None) -> dict[str, BaseSubagent]:
    active_retriever = retriever if retriever is not None else KeywordPolicyRetriever()
    return {
        "order_agent": OrderAccountAgent(),
        "refund_agent": RefundResolutionAgent(),
        "policy_agent": PolicyKnowledgeAgent(retriever=active_retriever),
    }


def _default_actions(ctx: AgentContext) -> list[dict[str, str]]:
    actions = [
        {"label": "Track my order", "prompt": "what happened to my order"},
        {"label": "Arrival ETA", "prompt": "when will my order arrive"},
        {"label": "My account", "prompt": "show my account"},
        {"label": "Refund policy", "prompt": "what is the refund policy"},
    ]
    if ctx.focused_order_number:
        actions[0] = {
            "label": f"Check {ctx.focused_order_number}",
            "prompt": f"check {ctx.focused_order_number}",
        }
    return actions


def _emit(
    event: AgentEvent,
    *,
    is_staff: bool,
    trace: list[dict[str, Any]],
    on_event: EventCallback | None,
    logger: AgentLogger,
    run_id: str,
) -> None:
    trace.append(event.to_dict())
    logger.log_event(event, run_id=run_id)
    if on_event is None:
        return
    if event.staff_only and not is_staff:
        return
    try:
        on_event(event)
    except Exception:
        LOGGER.exception("Error inside on_event callback for run_id=%s.", run_id)


def _load_conversation(
    conversation_id: int | None,
    ctx: AgentContext,
) -> tuple[Conversation | None, str | None]:
    """Load and ownership-verify a Conversation row. Returns `(conv, error_code)`."""
    if conversation_id is None:
        return None, None
    conv = (
        Conversation.objects.select_related("focused_order")
        .filter(pk=conversation_id)
        .first()
    )
    if conv is None:
        return None, "conversation_not_found"
    if conv.user_id != ctx.user_id:
        return None, "cross_account_blocked"
    return conv, None


def _hydrate_context_from_conversation(ctx: AgentContext, conv: Conversation | None) -> AgentContext:
    if conv is None:
        return ctx
    history = list(ctx.history)
    if not history:
        recent = list(
            conv.messages.order_by("-created_at", "-pk")[:HISTORY_WINDOW_SIZE]
        )
        recent.reverse()
        history = [
            {
                "role": msg.role,
                "content": msg.content,
                "citation": msg.citation,
                "run_id": msg.run_id,
            }
            for msg in recent
        ]
    focused_order = ctx.focused_order_number
    if not focused_order and conv.focused_order_id and conv.focused_order:
        focused_order = conv.focused_order.order_number
    return AgentContext(
        user_id=ctx.user_id,
        username=ctx.username,
        display_name=ctx.display_name,
        email=ctx.email,
        is_staff=ctx.is_staff,
        conversation_id=conv.pk,
        focused_order_number=focused_order,
        history=history,
    )


def _resolve_focused_order_fk(order_number: str | None, ctx: AgentContext) -> Order | None:
    if not order_number:
        return None
    qs = Order.objects.filter(order_number=order_number.upper())
    if not ctx.is_staff:
        if not ctx.email:
            return None
        qs = qs.filter(customer_email__iexact=ctx.email)
    return qs.first()


def _handle_confirmation(
    confirm_action: dict[str, Any],
    conv: Conversation | None,
    ctx: AgentContext,
    *,
    emit_fn: Callable[[AgentEvent], None],
) -> tuple[str, str, list[str], dict[str, Any] | None, str | None, list[str], list[dict[str, Any]]]:
    """Verify, consume one-time, revalidate, and execute (or dismiss) a stored pending confirmation.

    Returns: `(status, reply, guardrail_flags, card, focused_order_number, agents_invoked, actions)`.
    Never trusts client-supplied `tool_name` or `args`.
    """
    action_id = str(confirm_action.get("action_id") or "").strip()
    decision = str(confirm_action.get("decision") or "confirm").strip().lower()

    if not action_id or decision not in ("confirm", "dismiss"):
        return (
            "error",
            "Invalid confirmation request.",
            ["invalid_confirmation"],
            None,
            None,
            [],
            [],
        )

    if conv is None:
        return (
            "denied",
            "No active conversation was found for this confirmation.",
            ["invalid_confirmation"],
            None,
            None,
            [],
            [],
        )

    with transaction.atomic():
        # Lock matching assistant messages belonging ONLY to this conversation & user.
        candidates = list(
            Message.objects.select_for_update()
            .filter(
                conversation=conv,
                conversation__user_id=ctx.user_id,
                role=Message.Role.ASSISTANT,
                confirmation_payload__isnull=False,
            )
            .order_by("-created_at", "-pk")
        )
        target_msg: Message | None = None
        stored_payload: dict[str, Any] | None = None
        for msg in candidates:
            payload = msg.confirmation_payload
            if isinstance(payload, dict) and payload.get("action_id") == action_id:
                target_msg = msg
                stored_payload = dict(payload)
                break

        if target_msg is None or stored_payload is None:
            return (
                "denied",
                "That confirmation action could not be found for your conversation.",
                ["invalid_confirmation"],
                None,
                None,
                [],
                [],
            )

        current_state = str(stored_payload.get("status") or "pending").lower()
        if current_state != "pending":
            return (
                "denied",
                "This confirmation has already been used or dismissed.",
                ["replayed_confirmation"],
                None,
                None,
                [],
                [],
            )

        tool_name = str(stored_payload.get("tool_name") or "").strip()
        stored_args = dict(stored_payload.get("args") or {})

        if decision == "dismiss":
            stored_payload["status"] = "dismissed"
            stored_payload["resolved_at"] = utc_now_iso()
            target_msg.confirmation_payload = stored_payload
            target_msg.save(update_fields=["confirmation_payload"])
            return (
                "success",
                "Okay, I dismissed that action and did not make any changes.",
                [],
                None,
                stored_args.get("order_number"),
                [],
                [],
            )

        spec = TOOL_REGISTRY.get(tool_name)
        if spec is None or not spec.is_write:
            stored_payload["status"] = "rejected"
            stored_payload["resolved_at"] = utc_now_iso()
            target_msg.confirmation_payload = stored_payload
            target_msg.save(update_fields=["confirmation_payload"])
            return (
                "denied",
                "This action is no longer valid and was not executed.",
                ["invalid_confirmation"],
                None,
                None,
                [],
                [],
            )

        # Mark consumed before executing so replays are impossible even under contention.
        stored_payload["status"] = "confirmed"
        stored_payload["resolved_at"] = utc_now_iso()
        target_msg.confirmation_payload = stored_payload
        target_msg.save(update_fields=["confirmation_payload"])

    # Emit tool call and execute with confirmed=True (tool re-fetches live DB row & revalidates).
    emit_fn(
        AgentEvent(
            event="tool_call",
            data={"tool": tool_name, "args": stored_args, "confirmed": True},
            staff_only=True,
        )
    )
    res = execute_tool(tool_name, stored_args, ctx, confirmed=True)
    emit_fn(
        AgentEvent(
            event="tool_result",
            data={
                "tool": res.name,
                "ok": res.ok,
                "duration_ms": res.duration_ms,
                "error_code": res.error_code,
                "summary": res.summary,
            },
            staff_only=True,
        )
    )

    flags: list[str] = []
    if isinstance(res.data, dict):
        flags.extend(res.data.get("guardrail_flags", ()))

    agent_label = "refund_agent" if tool_name == "create_refund_request" else "order_agent"
    focused_num = stored_args.get("order_number")

    if not res.ok:
        run_status = "denied" if "cross_account_blocked" in flags else "error"
        if res.error_code in ("already_cancelled", "not_cancellable", "invalid_amount"):
            run_status = "denied"
        return (
            run_status,
            res.summary,
            flags,
            None,
            focused_num,
            [agent_label],
            [],
        )

    if tool_name == "cancel_order":
        order_num = res.data["order_number"]
        reply = (
            f"Done — I have cancelled order {order_num} "
            f"({res.data['quantity']} × {res.data['product_name']}, ${res.data['total_amount']})."
        )
    else:
        reply = (
            f"Done — I have submitted refund request {res.data['request_number']} "
            f"for order {res.data['order_number']} (${res.data['refund_amount']}, "
            f"status: {res.data['status_label']})."
        )
    return (
        "success",
        reply,
        flags,
        None,
        focused_num,
        [agent_label],
        [],
    )


def _strip_staff_fields(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            k: _strip_staff_fields(v)
            for k, v in value.items()
            if str(k).lower() != "agent_notes"
        }
    if isinstance(value, list):
        return [_strip_staff_fields(item) for item in value]
    return value


def _collect_sanitized_facts(
    subagent_results: list[AgentResult],
    *,
    is_staff: bool,
) -> list[dict[str, Any]]:
    """Collect tool outputs and grounded citations safe for LLM response synthesis."""
    facts: list[dict[str, Any]] = []
    for res in subagent_results:
        for tr in res.tool_results:
            if tr.ok and tr.data is not None:
                data = tr.data if is_staff else _strip_staff_fields(tr.data)
                facts.append(
                    {
                        "source": res.agent_name,
                        "tool": tr.name,
                        "data": data,
                    }
                )
        if res.citation:
            facts.append(
                {
                    "source": res.agent_name,
                    "citation": res.citation,
                    "policy_excerpt": res.reply,
                }
            )
    return facts


_TOOL_TO_AGENT = {
    "get_customer_profile": "order_agent",
    "list_customer_orders": "order_agent",
    "get_order_details": "order_agent",
    "list_products": "order_agent",
    "cancel_order": "order_agent",
    "get_refund_history": "refund_agent",
    "create_refund_request": "refund_agent",
    "search_knowledge_base": "policy_agent",
}

_TOOL_TO_INTENT = {
    "get_customer_profile": "account_summary",
    "list_customer_orders": "track_order",
    "get_order_details": "track_order",
    "list_products": "product_lookup",
    "cancel_order": "cancel_order",
    "get_refund_history": "refund_history",
    "create_refund_request": "request_refund",
    "search_knowledge_base": "policy_question",
}


def _run_llm_agent_loop(
    message: str,
    ctx: AgentContext,
    *,
    llm_provider: BaseLLMProvider,
    subagents: dict[str, BaseSubagent],
    retriever: BaseKnowledgeRetriever,
    emit_fn: Callable[[AgentEvent], None],
    guardrail_flags: list[str],
) -> dict[str, Any] | None:
    """Execute a bounded multi-step tool loop with strict backend security gating."""
    max_steps = int(getattr(settings, "AGENT_LOOP_MAX_STEPS", 5))
    tool_schemas = [
        {
            "name": spec.name,
            "description": spec.description,
            "parameters_schema": spec.parameters_schema,
        }
        for spec in TOOL_REGISTRY.values()
    ]

    agents_invoked: list[str] = []
    intents_seen: list[str] = []
    state: dict[str, Any] = {
        "card": None,
        "context_data": None,
        "citation": "",
        "actions": [],
        "confirmation_required": None,
        "focused_order_number": ctx.focused_order_number,
        "proposal_reply": "",
        "denied": False,
    }

    def record_agent(tool_name: str) -> None:
        agent_name = _TOOL_TO_AGENT.get(tool_name)
        if agent_name and agent_name not in agents_invoked:
            agents_invoked.append(agent_name)
        intent_name = _TOOL_TO_INTENT.get(tool_name)
        if intent_name and intent_name not in intents_seen:
            intents_seen.append(intent_name)

    def execute_fn(tool_name: str, args: dict[str, Any]) -> tuple[dict[str, Any], bool]:
        spec = TOOL_REGISTRY.get(tool_name)
        if spec is None:
            return {"ok": False, "error_code": "unknown_tool", "summary": f"Unknown tool '{tool_name}'."}, False

        record_agent(tool_name)

        # Write tools NEVER execute inside the loop; route through proposal + Confirmation Gate.
        if spec.is_write:
            if tool_name == "cancel_order":
                sub = subagents.get("order_agent") or OrderAccountAgent()
                res = sub.handle(message, ctx, intent="cancel_order", extra=args)
            else:
                sub = subagents.get("refund_agent") or RefundResolutionAgent()
                res = sub.handle(message, ctx, intent="request_refund", extra=args)

            for tr in res.tool_results:
                emit_fn(AgentEvent(event="tool_call", data={"tool": tr.name, "agent": res.agent_name}, staff_only=True))
                emit_fn(
                    AgentEvent(
                        event="tool_result",
                        data={
                            "tool": tr.name,
                            "ok": tr.ok,
                            "duration_ms": tr.duration_ms,
                            "error_code": tr.error_code,
                            "summary": tr.summary,
                        },
                        staff_only=True,
                    )
                )
            for flag in res.guardrail_flags:
                if flag not in guardrail_flags:
                    guardrail_flags.append(flag)
            if res.card is not None and state["card"] is None:
                state["card"] = res.card
            if res.context_data is not None and state["context_data"] is None:
                state["context_data"] = res.context_data
            if res.focused_order_number:
                state["focused_order_number"] = res.focused_order_number
            if res.actions:
                state["actions"] = list(res.actions)

            if res.confirmation_required is not None:
                state["confirmation_required"] = res.confirmation_required
                state["proposal_reply"] = res.reply
                return {"ok": True, "confirmation_required": True, "summary": res.reply}, True

            if "cross_account_blocked" in res.guardrail_flags:
                state["denied"] = True
                state["proposal_reply"] = res.reply
                return {"ok": False, "error_code": "not_found_or_denied", "summary": res.reply}, True

            return {"ok": res.ok, "summary": res.reply, "actions": res.actions}, False

        # Read-only tool execution through TOOL_REGISTRY with role/ownership checks.
        emit_fn(AgentEvent(event="tool_call", data={"tool": tool_name, "agent": _TOOL_TO_AGENT.get(tool_name, "loop")}, staff_only=True))
        tr = execute_tool(tool_name, args, ctx, retriever=retriever)
        emit_fn(
            AgentEvent(
                event="tool_result",
                data={
                    "tool": tr.name,
                    "ok": tr.ok,
                    "duration_ms": tr.duration_ms,
                    "error_code": tr.error_code,
                    "summary": tr.summary,
                },
                staff_only=True,
            )
        )

        if isinstance(tr.data, dict):
            for flag in tr.data.get("guardrail_flags", ()):
                if flag not in guardrail_flags:
                    guardrail_flags.append(flag)

        if tr.ok and isinstance(tr.data, dict):
            if tool_name == "get_order_details":
                state["focused_order_number"] = tr.data.get("order_number") or state["focused_order_number"]
                if state["card"] is None:
                    state["card"] = _build_order_card(tr.data)
                    state["context_data"] = _build_order_context(tr.data)
            elif tool_name == "get_customer_profile" and state["card"] is None:
                state["card"] = _build_account_card(tr.data)
            elif tool_name == "search_knowledge_base":
                hits = tr.data.get("hits") or []
                if hits and not state["citation"]:
                    state["citation"] = str(hits[0].get("citation") or "")
            elif tool_name == "get_refund_history":
                refunds = tr.data.get("refunds") or []
                if refunds and not state["focused_order_number"]:
                    state["focused_order_number"] = refunds[0].get("order_number")

        safe_data = tr.data if ctx.is_staff else _strip_staff_fields(tr.data)
        return {
            "ok": tr.ok,
            "summary": tr.summary,
            "error_code": tr.error_code,
            "data": safe_data,
        }, False

    loop_res = llm_provider.run_tool_loop(
        message,
        ctx,
        tool_schemas=tool_schemas,
        execute_fn=execute_fn,
        max_steps=max_steps,
    )
    if loop_res is None:
        return None

    if "cancel_order" in intents_seen:
        final_intent = "cancel_order"
    elif "request_refund" in intents_seen:
        final_intent = "request_refund"
    elif intents_seen:
        final_intent = intents_seen[0]
    else:
        final_intent = "fallback_help"

    if state["confirmation_required"] is not None:
        status = "awaiting_confirmation"
        reply = state["proposal_reply"]
    elif state["denied"] or "cross_account_blocked" in guardrail_flags:
        status = "denied"
        reply = state["proposal_reply"] or loop_res.reply or "Access denied."
    else:
        status = "success"
        reply = loop_res.reply or state["proposal_reply"]

    if not reply:
        return None

    return {
        "status": status,
        "intent": final_intent,
        "agents_invoked": agents_invoked,
        "reply": reply,
        "card": state["card"],
        "citation": state["citation"],
        "actions": state["actions"],
        "confirmation_required": state["confirmation_required"],
        "context_data": state["context_data"],
        "focused_order_number": state["focused_order_number"],
    }


def run_agent(
    message: str,
    ctx: AgentContext,
    *,
    confirm_action: dict[str, Any] | None = None,
    on_event: EventCallback | None = None,
    router: AgentRouter | None = None,
    subagents: dict[str, BaseSubagent] | None = None,
    retriever: BaseKnowledgeRetriever | None = None,
    logger: AgentLogger | None = None,
    llm_provider: BaseLLMProvider | None = None,
) -> AgentResponse:
    """Execute the 6-stage SupportDesk agent lifecycle and return an `AgentResponse`."""
    start_time = time.perf_counter()
    run_id = f"run-{uuid.uuid4().hex[:12]}"
    active_logger = logger if logger is not None else get_agent_logger()
    active_llm = llm_provider if llm_provider is not None else get_llm_provider()
    active_router = (
        router
        if router is not None
        else AgentRouter(llm_provider=active_llm, use_default_llm=False)
    )
    active_subagents = subagents if subagents is not None else _default_subagents(retriever)
    trace: list[dict[str, Any]] = []
    guardrail_flags: list[str] = []
    text = (message or "").strip()
    active_planner_name = active_router.planner_name

    def emit(event: AgentEvent) -> None:
        _emit(
            event,
            is_staff=ctx.is_staff,
            trace=trace,
            on_event=on_event,
            logger=active_logger,
            run_id=run_id,
        )

    def finalize(
        *,
        status: str,
        intent: str,
        agents_invoked: list[str],
        reply: str,
        card: dict[str, Any] | None = None,
        citation: str = "",
        actions: list[dict[str, Any]] | None = None,
        confirmation_required: PendingConfirmation | None = None,
        context_data: dict[str, Any] | None = None,
        focused_order_number: str | None = None,
        persist_conversation: Conversation | None = None,
    ) -> AgentResponse:
        if guardrail_flags:
            emit(
                AgentEvent(
                    event="guardrail_flags",
                    data={"flags": list(guardrail_flags)},
                    staff_only=True,
                )
            )
        if citation:
            emit(
                AgentEvent(
                    event="citation",
                    data={"citation": citation},
                    staff_only=False,
                )
            )

        action_list = list(actions or [])
        reply_preview = reply[:240]
        emit(
            AgentEvent(
                event="reply_preview",
                data={"preview": reply_preview, "status": status},
                staff_only=False,
            )
        )

        # Stage 6 — Persist messages & focused order on active Conversation.
        conv_id = persist_conversation.pk if persist_conversation is not None else ctx.conversation_id
        if persist_conversation is not None:
            try:
                title_updated = False
                if text and confirm_action is None:
                    Message.objects.create(
                        conversation=persist_conversation,
                        role=Message.Role.USER,
                        content=text,
                    )
                    if not persist_conversation.title:
                        persist_conversation.title = text[:120]
                        title_updated = True

                conf_payload = None
                if confirmation_required is not None:
                    conf_payload = confirmation_required.to_dict()
                    conf_payload["status"] = "pending"

                Message.objects.create(
                    conversation=persist_conversation,
                    role=Message.Role.ASSISTANT,
                    content=reply,
                    card_payload=card,
                    actions_payload=action_list,
                    confirmation_payload=conf_payload,
                    citation=citation[:240],
                    run_id=run_id,
                )

                update_fields = ["updated_at"]
                if title_updated:
                    update_fields.append("title")
                if focused_order_number:
                    order_fk = _resolve_focused_order_fk(focused_order_number, ctx)
                    if order_fk is not None and persist_conversation.focused_order_id != order_fk.pk:
                        persist_conversation.focused_order = order_fk
                        update_fields.append("focused_order")
                persist_conversation.save(update_fields=update_fields)
            except DatabaseError:
                LOGGER.exception("Failed persisting conversation messages for run_id=%s.", run_id)

        duration_ms = int((time.perf_counter() - start_time) * 1000)
        record = AgentRunRecord(
            run_id=run_id,
            actor_email=ctx.email or ctx.username,
            actor_name=ctx.display_name,
            actor_role="staff" if ctx.is_staff else "customer",
            planner_name=active_planner_name,
            conversation_id=conv_id,
            message=text if text else (f"confirm:{confirm_action.get('decision', '')}" if confirm_action else ""),
            intent=intent,
            agents_invoked=list(agents_invoked),
            status=status,
            total_duration_ms=duration_ms,
            steps=list(trace),
            guardrail_flags=list(guardrail_flags),
            citation=citation,
            reply_preview=reply_preview,
        )
        active_logger.record(record)

        return AgentResponse(
            run_id=run_id,
            conversation_id=conv_id,
            reply=reply,
            intent=intent,
            agents_invoked=list(agents_invoked),
            status=status,
            card=card,
            citation=citation,
            actions=action_list,
            confirmation_required=confirmation_required,
            context=context_data,
            focused_order_number=focused_order_number,
            trace=trace if ctx.is_staff else None,
        )

    # Stage 1 — Context Loading & conversation ownership check
    conv: Conversation | None = None
    try:
        conv, conv_err = _load_conversation(ctx.conversation_id, ctx)
    except DatabaseError:
        LOGGER.exception("Database error loading conversation for run_id=%s.", run_id)
        return finalize(
            status="error",
            intent="error",
            agents_invoked=[],
            reply="A temporary database error occurred while loading your conversation.",
        )

    if conv_err == "cross_account_blocked":
        guardrail_flags.append("cross_account_blocked")
        return finalize(
            status="denied",
            intent="denied",
            agents_invoked=[],
            reply="You do not have access to this conversation.",
        )
    if conv_err == "conversation_not_found":
        return finalize(
            status="error",
            intent="error",
            agents_invoked=[],
            reply="That conversation could not be found.",
        )

    ctx = _hydrate_context_from_conversation(ctx, conv)
    emit(
        AgentEvent(
            event="context_loaded",
            data={
                "conversation_id": ctx.conversation_id,
                "history_count": len(ctx.history),
                "focused_order_number": ctx.focused_order_number,
                "role": "staff" if ctx.is_staff else "customer",
            },
            staff_only=True,
        )
    )

    # Stage 1b — Bounded Multi-Step Agent Loop (when LLM provider + loop enabled)
    active_retriever = retriever if retriever is not None else KeywordPolicyRetriever()
    if (
        active_llm is not None
        and confirm_action is None
        and text
        and router is None
        and subagents is None
        and getattr(settings, "AGENT_LOOP_ENABLED", True)
    ):
        active_planner_name = f"{active_llm.provider_name}_loop"
        emit(
            AgentEvent(
                event="routed_to",
                data={"intent": "agent_loop", "agents": [], "planner": active_planner_name},
                staff_only=True,
            )
        )
        loop_outcome = _run_llm_agent_loop(
            text,
            ctx,
            llm_provider=active_llm,
            subagents=active_subagents,
            retriever=active_retriever,
            emit_fn=emit,
            guardrail_flags=guardrail_flags,
        )
        if loop_outcome is not None:
            return finalize(
                status=loop_outcome["status"],
                intent=loop_outcome["intent"],
                agents_invoked=loop_outcome["agents_invoked"],
                reply=loop_outcome["reply"],
                card=loop_outcome["card"],
                citation=loop_outcome["citation"],
                actions=loop_outcome["actions"],
                confirmation_required=loop_outcome["confirmation_required"],
                context_data=loop_outcome["context_data"],
                focused_order_number=loop_outcome["focused_order_number"],
                persist_conversation=conv,
            )
        active_planner_name = active_router.planner_name

    # Stage 2 — Intent Detection & Routing
    decision: RouteDecision = active_router.route(text, ctx, confirm_action=confirm_action)
    active_planner_name = decision.planner_name
    emit(
        AgentEvent(
            event="routed_to",
            data={
                "intent": decision.intent,
                "agents": list(decision.agents),
                "planner": decision.planner_name,
            },
            staff_only=True,
        )
    )

    # Stage 3a — Confirmation Gate path
    if decision.is_confirmation and confirm_action is not None:
        try:
            c_status, c_reply, c_flags, c_card, c_focus, c_agents, c_actions = _handle_confirmation(
                confirm_action,
                conv,
                ctx,
                emit_fn=emit,
            )
            for flag in c_flags:
                if flag not in guardrail_flags:
                    guardrail_flags.append(flag)
            return finalize(
                status=c_status,
                intent="confirm_action",
                agents_invoked=c_agents,
                reply=c_reply,
                card=c_card,
                actions=c_actions,
                focused_order_number=c_focus or ctx.focused_order_number,
                persist_conversation=conv,
            )
        except DatabaseError:
            LOGGER.exception("Database error processing confirmation for run_id=%s.", run_id)
            return finalize(
                status="error",
                intent="confirm_action",
                agents_invoked=[],
                reply="A temporary database error occurred while processing your confirmation.",
                persist_conversation=conv,
            )

    # Stage 3b — Empty message / fallback help
    if not text or decision.intent == "fallback_help":
        reply = (
            f"Hi {ctx.display_name}! I can check your order status, arrival timeline, "
            "account summary, refund history, product stock, or store policies."
        )
        return finalize(
            status="success",
            intent="fallback_help",
            agents_invoked=[],
            reply=reply,
            actions=_default_actions(ctx),
            focused_order_number=ctx.focused_order_number,
            persist_conversation=conv,
        )

    # Stage 3c — Subagent Execution
    try:
        subagent_results: list[AgentResult] = active_router.dispatch(
            decision,
            text,
            ctx,
            active_subagents,
        )
    except Exception:
        LOGGER.exception("Unhandled subagent execution failure for run_id=%s.", run_id)
        return finalize(
            status="error",
            intent=decision.intent,
            agents_invoked=list(decision.agents),
            reply="Sorry, I ran into an unexpected error while checking your request.",
            persist_conversation=conv,
        )

    # Stage 4 — Tool events & Guardrail aggregation
    agents_invoked: list[str] = []
    replies: list[str] = []
    actions: list[dict[str, Any]] = []
    card: dict[str, Any] | None = None
    context_data: dict[str, Any] | None = None
    citation = ""
    confirmation_required: PendingConfirmation | None = None
    focused_order_number = ctx.focused_order_number
    any_error = False

    for res in subagent_results:
        agents_invoked.append(res.agent_name)
        for tr in res.tool_results:
            emit(
                AgentEvent(
                    event="tool_call",
                    data={"tool": tr.name, "agent": res.agent_name},
                    staff_only=True,
                )
            )
            emit(
                AgentEvent(
                    event="tool_result",
                    data={
                        "tool": tr.name,
                        "ok": tr.ok,
                        "duration_ms": tr.duration_ms,
                        "error_code": tr.error_code,
                        "summary": tr.summary,
                    },
                    staff_only=True,
                )
            )
        for flag in res.guardrail_flags:
            if flag not in guardrail_flags:
                guardrail_flags.append(flag)
        if res.reply and res.reply not in replies:
            replies.append(res.reply)
        if card is None and res.card is not None:
            card = res.card
        if context_data is None and res.context_data is not None:
            context_data = res.context_data
        if not citation and res.citation:
            citation = res.citation
        if res.focused_order_number:
            focused_order_number = res.focused_order_number
        if confirmation_required is None and res.confirmation_required is not None:
            confirmation_required = res.confirmation_required
        for act in res.actions:
            if act not in actions:
                actions.append(act)
        if not res.ok:
            any_error = True

    # Stage 5 — Status & Response Aggregation
    combined_reply = "\n\n".join(replies) if replies else "I couldn't process that request."
    if confirmation_required is not None:
        status = "awaiting_confirmation"
    elif "cross_account_blocked" in guardrail_flags:
        status = "denied"
    elif any_error and not replies:
        status = "error"
    else:
        status = "success"

    if (
        active_llm is not None
        and status == "success"
        and confirmation_required is None
        and not any_error
    ):
        facts = _collect_sanitized_facts(subagent_results, is_staff=ctx.is_staff)
        if facts:
            synthesized = active_llm.synthesize_reply(
                text,
                ctx,
                intent=decision.intent,
                draft_reply=combined_reply,
                citation=citation,
                facts=facts,
            )
            if synthesized:
                combined_reply = synthesized

    return finalize(
        status=status,
        intent=decision.intent,
        agents_invoked=agents_invoked,
        reply=combined_reply,
        card=card,
        citation=citation,
        actions=actions,
        confirmation_required=confirmation_required,
        context_data=context_data,
        focused_order_number=focused_order_number,
        persist_conversation=conv,
    )
