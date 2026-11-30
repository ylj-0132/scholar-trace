"""Replay a verified DSH DECIDE fixture through the Python CLI and compare public results.

Pass the decided/ directory printed by verify_cli.py. This controls the model
answers and PDF; it measures runtime behavior, not model quality or pricing.
"""
import argparse
from collections import Counter
from datetime import datetime, timezone
import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import subprocess
import sys
from threading import Thread

from deep_research import paper_agent_runtime as runtime
from deep_research.experiment import ROLE_MODELS


ROOT = Path(__file__).resolve().parents[2]
PDF = ROOT / "paper/memory/lightweight.pdf"
PROMPTS = {getattr(runtime, role.upper() + "_SYSTEM_PROMPT"): role for role in ROLE_MODELS}


def read_json(path):
    return json.loads(path.read_text(encoding="utf8"))


def replay(trace, body, calls):
    content = next(m["content"] for m in body["messages"] if m["role"] == "user")
    user = json.loads(content if isinstance(content, str) else content[0]["text"])
    role = PROMPTS[body["messages"][0]["content"]]
    assert body["model"] == ROLE_MODELS[role].removeprefix("openai/")
    calls[role] += 1
    if role == "master":
        action = trace["actions"][calls[role] - 1]["action"]
        questions = action.get("questions", [])
        rubrics = action.get("taskRubrics", [])
        return {**action, "tasks": [
            {"question": question, "source_scope": "paper", "rubric_ids": rubrics[i] if rubrics else []}
            for i, question in enumerate(questions)
        ], "reflection_focus": action.get("focus"),
            "stop_reason_code": "evidence_sufficient" if action["kind"] == "DECIDE" else None,
            "independence_rationale": ("The scope check uses prior evidence. Workers read separate questions."
                                       if action["kind"] == "READ_PAPER_AND_REFLECT" else ""),
            "conclusion_at_risk": "The ablation may measure factual fidelity.",
            "missing_evidence": "The paper's conflict rule and measured outcome.",
            "expected_judgment_delta": "Distinguish downstream F1 from fidelity."}
    if role in {"locator", "evidence"}:
        findings = [f for f in trace["findings"] if f["question"] == user["question"]]
        assert findings
        pages = sorted({p for f in findings for p in f["pages"]})
        if role == "locator":
            assert user["compact_page_index"]
            return {"page_ranges": [{"start": p, "end": p} for p in pages],
                    "rationale": "Read the matched LightMem method or experiment pages."}
        text = {p["page_number"]: p["text"] for p in user["selected_pages"]}
        assert sorted(text) == pages and len([b for b in content if b["type"] == "image_url"]) == len(pages)
        for f in findings:
            assert all(any(e["content"] in text[p] for p in f["pages"]) for e in f["evidence"])
        return {"findings": [{**f, "finding": f["text"]} for f in findings]}
    if role == "reflection":
        item = trace["reflection_reports"][calls[role] - 1]
        return {k: item[k] for k in ("reflection_memo", "rubric_notes")}
    judgment = trace["final_judgment"]
    return {k: judgment[k] for k in ("assessment", "key_findings", "method_understanding", "detail_dispositions")}


def compare(source):
    trace = read_json(source / "result.json")["trace"]
    assert trace["outcome"] == "DECIDE"
    failures, calls = [], Counter()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_POST(self):
            try:
                assert self.path == "/v1/chat/completions"
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                payload = replay(trace, body, calls)
            except Exception as error:
                failures.append(repr(error))
                self.send_error(400)
                return
            message = {"role": "assistant", "content": json.dumps(payload)}
            data = json.dumps({"id": "fixture", "object": "chat.completion", "model": body["model"],
                               "created": 1, "choices": [{"index": 0, "message": message,
                                                         "finish_reason": "stop"}]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    run = source.parent / datetime.now(timezone.utc).strftime("python-decided-%H%M%S-%f")
    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        server_thread = Thread(target=server.serve_forever, daemon=True)
        server_thread.start()
        try:
            env = {**os.environ, "LITELLM_API_BASE": f"http://127.0.0.1:{server.server_port}/v1",
                   "OPENAI_API_KEY": "offline-fixture", "NO_PROXY": "127.0.0.1,localhost",
                   "LITELLM_LOCAL_MODEL_COST_MAP": "True"}
            result = subprocess.run([sys.executable, "-B", "-m", "deep_research", "audit", "--backend",
                                     "python", str(PDF), "--output", str(run)], cwd=ROOT, env=env, timeout=240)
        finally:
            server.shutdown()
            server_thread.join()
    assert not failures, failures
    assert result.returncode == 0, run
    public = read_json(run / "result.json")
    assert public["judgment_status"] == "decided", public["trace"]["stop_reason"]
    native, legacy = read_json(source / "manifest.json"), read_json(run / "manifest.json")
    for field in ("paper_sha256", "worker_parallelism", "adaptive_max_rounds", "max_reflections",
                  "reflection_context_mode", "prompt_layout", "role_models"):
        assert native[field] == legacy[field], field
    python = public["trace"]
    assert [s["action"]["kind"] for s in python["steps"]] == [s["action"]["kind"] for s in trace["steps"]]
    assert calls == {"master": 3, "reflection": 2, "synthesis": 1, "locator": 3, "evidence": 3}, calls
    by_id = {}
    for step in python["steps"]:
        for t, task in enumerate(step["results"], 1):
            for i, f in enumerate(task["structured_findings"], 1):
                by_id[f"r{step['round_number']}-t{t}-f{i}"] = (f, task["pages_read"])
    assert set(by_id) == {f["id"] for f in trace["findings"]}
    for native_finding in trace["findings"]:
        f, pages = by_id[native_finding["id"]]
        assert set(native_finding["pages"]) <= set(pages)
        assert (f["finding"], f["evidence"]) == (native_finding["text"], native_finding["evidence"])
    for key in ("assessment", "detail_retention_status"):
        assert python["final_judgment"][key] == trace["final_judgment"][key]
    for key, source_key in (("key_findings", "finding"), ("method_understanding", "section_id")):
        def sources(judgment):
            entries = judgment[key] if key == "key_findings" else judgment[key]["sections"]
            return [(item[source_key], sorted(item.get("source_finding_ids", []))) for item in entries]
        assert sources(python["final_judgment"]) == sources(trace["final_judgment"])
    comparison = {
        "dsh_result": "../" + source.name + "/result.json", "python_result": "result.json",
        "paper_sha256": native["paper_sha256"], "role_models": native["role_models"],
        "judgment_status": public["judgment_status"],
        "actions": [step["action"]["kind"] for step in python["steps"]],
        "matched_evidence": [{"finding_id": f["id"], "pages": f["pages"], "evidence": f["evidence"]}
                             for f in trace["findings"]],
        "detail_retention_status": python["final_judgment"]["detail_retention_status"],
        "python_requests_by_role": calls,
        "controls": "Both public CLIs read the same PDF with the same questions, selected pages, "
                    "scripted answers, role models, round budget and reflection settings.",
        "differences": "Python uses OpenAI-compatible JSON responses and sends rendered pages in "
                       "the Evidence prompt. DSH uses the Messages API, grants page access through "
                       "a tool, and records validation retries and child sessions. The scripted "
                       "replay measures contract and provenance parity. Model quality and real "
                       "provider costs were outside this comparison.",
    }
    (run / "comparison.json").write_text(json.dumps(comparison, indent=2) + "\n", encoding="utf8")
    print(f"Matched Python CLI: {sum(calls.values())} localhost requests; {len(by_id)} sourced findings. {run}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("decided", type=Path)
    compare(parser.parse_args().decided.resolve())
