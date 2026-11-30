"""Project a terminal DSH checkpoint into the public paper audit result."""

from dataclasses import asdict, fields

from .dsh.contract_bridge import audit_state, conclusion_caveat
from .paper_agent import FinalJudgment
from .paper_agent_runtime import DECISION_CHECKLIST
from .rubric_content import build_rubric_content


def checkpoint_trace(state: dict, root_id: str, paper: str) -> dict:
    status = state["status"]
    if status not in {"decided", "budget_exhausted", "needs_human"}:
        raise ValueError("DSH returned a nonterminal checkpoint")
    findings = state["findings"]
    by_id = {item["id"]: item for item in findings}
    judgment = None
    report = state.get("report")
    if status in {"decided", "budget_exhausted"}:
        if not isinstance(report, dict) or not isinstance(report.get("report"), str) or not report["report"].strip():
            raise ValueError("DSH checkpoint is missing the synthesis report")
        source_ids = report.get("source_ids")
        if not isinstance(source_ids, list) or not source_ids or not set(source_ids) <= by_id.keys():
            raise ValueError("DSH report is missing valid finding sources")
        conclusions = report.get("conclusions")
        if not isinstance(conclusions, list) or not conclusions:
            raise ValueError("DSH report is missing conclusions")
        key_findings = []
        for conclusion in conclusions:
            if not isinstance(conclusion, dict) or not isinstance(conclusion.get("text"), str) or not conclusion["text"].strip():
                raise ValueError("DSH report contains an empty conclusion")
            ids = conclusion.get("source_finding_ids")
            if not isinstance(ids, list) or not ids or not set(ids) <= set(source_ids):
                raise ValueError("DSH conclusion is missing valid finding sources")
            key_findings.append({
                "finding": conclusion["text"],
                "source_finding_ids": ids,
                "evidence": [item for source in ids for item in by_id[source]["evidence"]],
                "caveat": conclusion_caveat(conclusion),
            })
            if conclusion.get("source_entry_finding_ids"):
                key_findings[-1]["source_entry_finding_ids"] = conclusion["source_entry_finding_ids"]
        judgment = {field.name: report[field.name] for field in fields(FinalJudgment) if field.name in report}
        judgment.update(assessment=report["report"], key_findings=key_findings, source_ids=source_ids)
        if "session_id" in report:
            judgment["session_id"] = report["session_id"]

    actions = state["actions"]
    last_action = actions[-1]["action"] if actions else {}
    assessment = judgment["assessment"] if judgment else last_action.get("assessment")
    history = audit_state(state)
    reflections = [
        {**native, **asdict(normalized)}
        for native, normalized in zip(state["reflections"], history.reflection_reports, strict=True)
    ]
    return {
        "source_document": paper,
        "outcome": {"decided": "DECIDE", "needs_human": "NEEDS_HUMAN",
                    "budget_exhausted": "BUDGET_EXHAUSTED"}[status],
        "stop_reason": last_action.get("rationale") or status,
        "stop_reason_code": status,
        "assessment": assessment,
        "final_judgment": judgment,
        "rubric_content": (report or {}).get("rubric_content") or build_rubric_content(history, DECISION_CHECKLIST),
        "steps": [asdict(step) for step in history.steps],
        "actions": actions,
        "reflection_reports": reflections,
        "findings": findings,
        "dsh_root_session_id": root_id,
        "locator_workflows": state["locator_workflows"],
    }
