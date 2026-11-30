"""Exercise both synthesized terminal states of the public DSH CLI against LightMem."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback
from datetime import datetime, timezone
from threading import Event

from pypdf import PdfReader
from deep_research.experiment import ROLE_MODELS
from deep_research.paper_agent_runtime import DECISION_CHECKLIST
from deep_research.paper_understanding import METHOD_REVIEW_ASPECTS, METHOD_SECTION_IDS
from offline import model, response, ROOT


PDF = ROOT / "paper/memory/lightweight.pdf"
HISTORICAL = ROOT / "data/audits/lightmem-20260922-reading-01"


def read_json(path):
    return json.loads(path.read_text(encoding="utf8"))


def exhausted_report(task):
    """The budget path ends with a different finding set than the DECIDE fixture."""
    assert len(task["actions"]) == 5 and task["actions"][-1]["action"]["kind"] == "READ_PAPER"
    details = task["rubric_content"]["key_details"]
    evaluation = [item for item in details if item["destination"] == "evaluation"]
    method = [item for item in details if item["destination"] == "method"]
    conclusions = [{"text": item["text"], "source_finding_ids": item["source_finding_ids"]}
                   for item in evaluation]
    sections = [
        {"section_id": name, "explanation": "Conflict resolution uses temporal cues.", "basis": "paper",
         "source_finding_ids": sorted({source for item in method for source in item["source_finding_ids"]})}
        if name == "method_workflow" else
        {"section_id": name, "explanation": "Unresolved in this bounded run.", "basis": "unresolved"}
        for name in METHOD_SECTION_IDS
    ]
    payload = {
        "report": "The cited pages describe conflict resolution and downstream evaluation.",
        "source_ids": [item["id"] for item in task["findings"]], "conclusions": conclusions,
        "method_understanding": {"sections": sections},
        "detail_dispositions": [
            {"detail_id": item["id"], "status": "retained", "reason": "Included with its source.",
             "report_quote": item["text"], "source_finding_ids": item["source_finding_ids"],
             **({"final_finding_index": evaluation.index(item) + 1} if item in evaluation
                else {"method_section_id": "method_workflow"})} for item in details
        ],
    }
    return {"type": "text", "text": json.dumps(payload)}


def responder(status, models, observed):
    table_evidence_started = Event()

    def respond(body):
        first = next(m for m in body["messages"] if m["role"] == "user")["content"][0]["text"]
        role = "master" if first.startswith("Start the paper audit.") else json.loads(first)["role"]
        assert body["model"] == models[role], (role, body["model"], models[role])
        observed.add(role)
        if not first.startswith("Start the paper audit."):
            task = json.loads(first)
            assert f"ScholarTrace role: {role}" in json.dumps(body.get("system", ""))
            if status == "decided":
                # Hold one Locator until its sibling has actually reached Evidence.
                if role == "evidence" and task["question"] == "What does Table 6 measure?":
                    table_evidence_started.set()
                if role == "locator" and task["question"] == "What rule governs conflicts?":
                    assert table_evidence_started.wait(10), "Evidence waited for the sibling Locator"
            if status == "budget_exhausted" and role == "synthesis":
                return exhausted_report(task)
            try:
                return response(body)
            except AssertionError as error:
                line = traceback.extract_tb(error.__traceback__)[-1]
                raise AssertionError(f"{role} fixture at line {line.lineno}: {line.line}") from error
        assert [tool["name"] for tool in body["tools"]] == ["audit_action"]
        tag_group = body["tools"][0]["input_schema"]["properties"]["task_rubric_ids"]["items"]
        assert tag_group["maxItems"] == 2 and tag_group["uniqueItems"] is True
        assert set(tag_group["items"]["enum"]) == set(DECISION_CHECKLIST)
        results = [block for message in body["messages"] for block in message["content"]
                   if block["type"] == "tool_result"]
        assert not any(r.get("is_error") for r in results), results
        if status == "decided":
            # The original fixture includes a deliberate runtime restart. Replay its
            # Master decisions within one CLI command and provide the public stop review.
            scripted = {**body, "messages": [
                {"role": "user", "content": [{"type": "text", "text": "Start LightMem audit."}]},
                {"role": "user", "content": [{"type": "text", "text": "Continue LightMem audit."}, *results]},
            ]}
            block = response(scripted)
            if block.get("input", {}).get("kind") == "DECIDE":
                block["input"]["method_review"] = {
                    "summary": "Conflict handling and the downstream ablation have page evidence.",
                    "checked_aspects": list(METHOD_REVIEW_ASPECTS),
                    "source_finding_ids": ["r1-t1-f1", "r1-t1-f2"],
                    "essential_finding_ids": ["r1-t1-f1"],
                    "stop_reason": "Selected evidence answers the scoped fixture questions.",
                }
            return block
        actions = [
            {"kind": "READ_PAPER", "questions": ["How are conflicting writes and updates assessed?"],
             "task_rubric_ids": [["key_details_and_assumptions"]]},
            {"kind": "REFLECT", "focus": "Scope of the downstream ablation",
             "reflection_finding_ids": ["r1-t1-f2"], "reflection_rubric_ids": ["method_workflow"]},
            {"kind": "READ_PAPER", "questions": ["What does Table 6 measure?"]},
            {"kind": "READ_PAPER", "questions": ["How are conflicts resolved?"]},
            {"kind": "READ_PAPER", "questions": ["Which writes does Table 6 perturb?"]},
        ]
        if len(results) == len(actions):
            return {"type": "text", "text": "Audit complete."}
        return {"type": "tool_use", "id": f"round-{len(results) + 1}", "name": "audit_action",
                "input": actions[len(results)]}
    return respond


def verify(run, status, pages):
    plugins = read_json(run / "audit.yml")[-1]["insert"]
    assert not {"workflow-ptc", "ptc-runtime-node"}.intersection(plugin["id"] for plugin in plugins)
    public = read_json(run / "result.json")
    assert public["status"] == "completed" and public["judgment_status"] == status, public.keys()
    assert read_json(run / "progress.json")["status"] == read_json(run / "manifest.json")["status"] == "completed"
    trace = public["trace"]
    assert trace["stop_reason_code"] == status
    native = read_json(run / "evidence-trace.json")
    assert native["status"] == status and native["round"] == (3 if status == "decided" else 5)
    sessions = {}
    for log in (run / "dsh/sessions").rglob("*.jsonl"):
        header, *events = map(json.loads, log.read_text(encoding="utf8").splitlines())
        assert any(e["type"] == "turn/end" for e in events)
        sessions[header["id"]] = (header, {e["seq"]: e for e in events if "seq" in e})
    root = native["root_session_id"]
    assert trace["dsh_root_session_id"] == root
    root_events = sessions[root][1]
    checkpoint = root_events[native["checkpoint_seq"]]
    assert checkpoint["type"] == "tool/result" and not checkpoint["data"]["message"]["isError"]
    state = json.loads(checkpoint["data"]["message"]["content"][0]["text"])
    assert state["round"] == native["round"] and state["status"] == status
    assert state["paper_sha256"] == read_json(HISTORICAL / "manifest.json")["paper_sha256"]
    kinds = [item["action"]["kind"] for item in state["actions"]]
    assert kinds == (["READ_PAPER", "READ_PAPER_AND_REFLECT", "DECIDE"] if status == "decided" else
                     ["READ_PAPER", "REFLECT", "READ_PAPER", "READ_PAPER", "READ_PAPER"])
    report = state["report"]
    assert report["detail_retention_status"] == "complete", report["detail_retention_warnings"]
    assert trace["final_judgment"]["assessment"] == report["report"]
    findings = {f["id"]: f for f in state["findings"]}
    assert trace["findings"] == state["findings"]
    assert trace["final_judgment"]["source_ids"] == report["source_ids"]
    for step, action in zip(trace["steps"], state["actions"], strict=True):
        assert step["action"]["kind"] == action["action"]["kind"]
        assert [task["question"] for task in step["action"]["tasks"]] == action["action"].get("questions", [])
    assert set(report["source_ids"]) == set(findings) == {item["finding_id"] for item in native["sources"]}
    for item in native["sources"]:
        f = findings[item["finding_id"]]
        for role in ("session_id", "locator_session_id"):
            assert item[role] == f[role] and sessions[item[role]][0]["parentSession"] == root
        assert item["pages"] == f["pages"]
        events = sessions[item["session_id"]][1]
        read_pages = set()
        for read in item["reads"]:
            call, result = events[read["call_seq"]], events[read["result_seq"]]
            assert call["type"] == "tool/call" and call["data"]["name"] == "read_evidence_pages"
            assert result["type"] == "tool/result" and not result["data"]["message"]["isError"]
            assert call["seq"] in result["sourceEventSeqs"]
            assert json.loads(call["data"]["arguments"])["pages"] == read["pages"]
            read_pages.update(read["pages"])
        assert set(f["pages"]) <= read_pages
        for evidence in f["evidence"]:
            assert any(evidence["content"] in pages[p] for p in f["pages"]), evidence
    assert set(p for f in findings.values() for p in f["pages"]) == {9, 12, 16}
    return len(findings), len(sessions)


def main():
    assert hashlib.sha256(PDF.read_bytes()).hexdigest() == read_json(HISTORICAL / "manifest.json")["paper_sha256"]
    reader = PdfReader(PDF)
    pages = {p: " ".join(reader.pages[p - 1].extract_text().split()) for p in (9, 12, 16)}
    for page, snippets in {9: ["SLM-3 50% write noise 3.78 22.45"], 12: ["temporal cues and accumulated evidence strength"],
                           16: ["Reasoning accuracy (F1)", "4.12 (full)", "3.96 (no update)"]}.items():
        assert all(snippet in pages[page] for snippet in snippets), (page, snippets)
    runs = ROOT / "data/local-dsh-audit" / datetime.now(timezone.utc).strftime("cli-%Y%m%d-%H%M%S-%f")
    for status in ("decided", "budget_exhausted"):
        run = runs / status
        models = ROLE_MODELS if status == "decided" else dict.fromkeys(ROLE_MODELS, "deepseek-flash")
        observed = set()
        with model(responder(status, models, observed)) as (url, calls, failures):
            env = {**os.environ, "SCHOLARTRACE_DSH_BASE_URL": url, "SCHOLARTRACE_DSH_MODEL": "deepseek-flash",
                   "SCHOLARTRACE_DSH_PROTOCOL": "messages",
                   "SCHOLARTRACE_DSH_API_KEY": "offline-fixture", "NO_PROXY": "127.0.0.1,localhost"}
            if status == "decided":
                env.pop("SCHOLARTRACE_DSH_MODEL")
            cli = subprocess.run([sys.executable, "-B", "-m", "deep_research", "audit",
                                  str(PDF), "--output", str(run)], cwd=ROOT, env=env, timeout=240)
        assert not failures, failures
        assert cli.returncode == 0, (cli.returncode, run)
        assert observed == models.keys() and read_json(run / "manifest.json")["role_models"] == models
        findings, sessions = verify(run, status, pages)
        print(f"{status}: {len(calls)} localhost requests, {findings} findings, {sessions} sessions. {run}", flush=True)


if __name__ == "__main__":
    main()
