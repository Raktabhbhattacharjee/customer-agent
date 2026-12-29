"""Presentation data for the agent execution dashboard."""

from .logger import get_agent_log_store


def dashboard_data(*, query="", status="", role="", subagent=""):
    """Build summary metrics and display rows from the existing run store."""
    store = get_agent_log_store()
    all_runs = store.list_recent()
    calls = sum(
        step.get("event") == "tool_call"
        for run in all_runs for step in run.steps
    )
    attention = sum(
        run.status in {"awaiting_confirmation", "denied", "error"}
        or bool(run.guardrail_flags)
        for run in all_runs
    )
    count = len(all_runs)
    metrics = [
        {"label": "Total Runs", "value": count},
        {"label": "Tool Calls Executed", "value": calls,
         "caption": f"{calls / count if count else 0:.1f} per run"},
        {"label": "Average Latency", "value": f"{sum(r.total_duration_ms for r in all_runs) / count if count else 0:.1f} ms"},
        {"label": "Attention Needed", "value": attention},
    ]
    runs = []
    for run in store.list_recent(search=query, status=status, role=role, subagent=subagent):
        timeline = []
        for step in run.steps:
            event = step.get("event", "")
            data = step.get("data") or {}
            parts = [event]
            if event in {"tool_call", "tool_result"}:
                if data.get("tool"):
                    parts.append(str(data["tool"]))
                if event == "tool_result":
                    if "ok" in data:
                        parts.append("success" if data["ok"] else "failed")
                    if "duration_ms" in data:
                        parts.append(f'{data["duration_ms"]} ms')
                    if data.get("error_code"):
                        parts.append(str(data["error_code"]))
            if step.get("timestamp"):
                parts.append(str(step["timestamp"]))
            timeline.append(" · ".join(parts))
        runs.append({
            "run_id": run.run_id, "conversation_id": run.conversation_id,
            "agents_invoked": run.agents_invoked, "status": run.status,
            "created_at": run.created_at, "intent": run.intent,
            "total_duration_ms": run.total_duration_ms, "timeline": timeline,
        })
    def filter_options(label, name, selected, values):
        return {
            "label": label, "name": name, "selected": selected,
            "options": [{"value": value, "label": value.replace("_", " ").title()}
                        for value in sorted(set(values) | ({selected} if selected else set()))],
        }

    filters = [
        filter_options("Status", "status", status,
                       {"success", "awaiting_confirmation", "denied", "error"} | {r.status for r in all_runs}),
        filter_options("Role", "role", role, {"customer", "staff"} | {r.actor_role for r in all_runs}),
        filter_options("Subagent", "subagent", subagent,
                       {agent for r in all_runs for agent in r.agents_invoked}),
    ]
    return {"metrics": metrics, "runs": runs, "query": query, "filters": filters}
