import json
from pathlib import Path
from unittest.mock import patch

import pytest

from deep_research import dsh_recovery as recovery


def _source(tmp_path, trailing=()):
    root = "root"
    source = tmp_path / "source"
    path = source / "dsh" / "sessions" / "cwd" / root / "session.v4.jsonl"
    path.parent.mkdir(parents=True)
    state = {"checkpoint_version": 1, "paper_sha256": "paper", "round": 1, "status": "running",
             "findings": [], "reflections": []}
    rows = [
        {"type": "session", "version": 4, "id": root, "cwd": str(source)},
        {"seq": 0, "type": "turn/start"},
        {"seq": 1, "type": "tool/call", "data": {"name": "audit_action", "callId": "first"}},
        {"seq": 2, "type": "tool/result", "sourceEventSeqs": [1], "data": {"message": {
            "toolCallId": "first", "isError": False, "content": [{"text": json.dumps(state)}]}}},
        {"seq": 3, "type": "turn/end", "data": {"reason": {"kind": "completed"}}},
        *trailing,
    ]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf8")
    (source / "manifest.json").write_text(json.dumps({"backend": "dsh", "paper_sha256": "paper"}))
    (source / "audit.yml").write_text(json.dumps([{"insert": [{"id": "scholartrace", "config": {
        "rootId": root, "paperSha256": "paper"}}]}]))
    with recovery.run_lock(source):
        pass
    return source


def test_read_only_diagnosis(tmp_path):
    source = _source(tmp_path)
    before = {p: p.read_bytes() for p in source.rglob("*") if p.is_file()}
    report = recovery.recover(source)
    assert (report["committed_round"], report["status"], report["resumable"]) == (1, "running", True)
    assert before == {p: p.read_bytes() for p in source.rglob("*") if p.is_file()}


def test_mid_round_interruption_refuses_resume_before_output_creation(tmp_path):
    source = _source(tmp_path, [
        {"seq": 4, "type": "turn/start"},
        {"seq": 5, "type": "tool/call", "data": {"name": "audit_action", "callId": "second"}},
    ])
    destination = tmp_path / "resumed"
    report = recovery.recover(source)
    assert report["committed_round"] == 1 and report["unfinished_actions"] == ["second"]
    assert not report["resumable"]
    with pytest.raises(ValueError, match="fresh audit"):
        recovery.recover(source, destination)
    assert not destination.exists()


def test_active_audit_refuses_recovery(tmp_path):
    source = _source(tmp_path)
    (source / ".dsh-run.lock").unlink()
    with recovery.run_lock(source), pytest.raises(ValueError, match="still active"):
        recovery.recover(source, tmp_path / "copy")


def test_root_repairs_invalid_action_then_stops_on_uncommitted_child_failure(tmp_path, monkeypatch):
    pytest.importorskip("deepseek_harness")
    from deep_research.experiment import run_audit

    repo = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(repo / "variants" / "dsh-audit"))
    from offline import model
    from verify_cli import PDF

    if not PDF.is_file():
        pytest.skip("local LightMem PDF is required for the SDK integration fixture")
    calls = []
    def respond(body):
        text = body["messages"][0]["content"][0]["text"]
        if text.startswith("{"):
            assert json.loads(text)["role"] == "locator"
            calls.append("locator")
            assert [tool["name"] for tool in body["tools"]] == ["structured_output"]
            return {"type": "tool_use", "id": "unreadable-page",
                    "name": "structured_output", "input": {"pages": [999]}}
        calls.append("master")
        args = {"kind": "READ_PAPER", "questions": ["How is memory retrieved?"]}
        if len(calls) == 1:
            args["related_finding_ids"] = [["nonexistent"]]
        if len(calls) > 2:
            return {"type": "text", "text": "Unexpected later Master request."}
        return {"type": "tool_use", "id": f"action-{len(calls)}", "name": "audit_action", "input": args}

    output = tmp_path / "audit"
    monkeypatch.setenv("SCHOLARTRACE_DSH_PROTOCOL", "messages")
    monkeypatch.setenv("SCHOLARTRACE_DSH_API_KEY", "offline-fixture")
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    with model(respond) as (url, _, failures):
        monkeypatch.setenv("SCHOLARTRACE_DSH_BASE_URL", url)
        assert run_audit(PDF, output) == 1
    assert not failures, failures
    assert calls == ["master", "master", "locator"]
    report = recovery.recover(output)
    assert not report["resumable"] and report["committed_round"] == 0
    assert "round 1 failed" in recovery._read(output / "result.json")["error"]
    root = next((output / "dsh").rglob(f'{report["root_session_id"]}/session.v4.jsonl'))
    events = list(map(json.loads, root.read_text("utf8").splitlines()))
    marker, = [e for e in events if e["type"] == "scholartrace/audit-failed"]
    assert marker["data"]["callId"] == "action-2"
    assert any("invalid_locator_pages" in str(e["data"]["message"]["content"]) for e in events
               if e["type"] == "tool/result" and e["data"]["message"]["toolCallId"] == "action-2")


def test_real_sdk_restores_committed_boundary(tmp_path, monkeypatch):
    pytest.importorskip("deepseek_harness")
    from deep_research import dsh_backend
    from deep_research.experiment import AuditConfig, ROLE_MODELS, run_audit

    repo = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(repo / "variants" / "dsh-audit"))
    from offline import model
    from verify_cli import PDF, responder

    if not PDF.is_file():
        pytest.skip("local LightMem PDF is required for the SDK integration fixture")
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    monkeypatch.setenv("SCHOLARTRACE_DSH_MODEL", "deepseek-flash")
    monkeypatch.setenv("SCHOLARTRACE_DSH_API_KEY", "offline-fixture")
    monkeypatch.setenv("SCHOLARTRACE_DSH_PROTOCOL", "messages")
    fixture = responder("decided", dict.fromkeys(ROLE_MODELS, "deepseek-flash"), set())

    def respond(body):
        blocks = [b for message in body["messages"] for b in message["content"]]
        texts = [b["text"] for b in blocks if b["type"] == "text"]
        results = [b for b in blocks if b["type"] == "tool_result"]
        if (texts[0].startswith("Start the paper audit.") and len(results) == 1
                and "Continue the paper audit." not in texts):
            return {"type": "text", "text": "First round committed."}
        return fixture(body)

    run_turn = dsh_backend._run_turn

    def interrupt_before_next_turn(client, root, prompt, deadline, steps):
        if prompt.startswith("Continue"):
            raise RuntimeError("Injected stop at committed boundary")
        return run_turn(client, root, prompt, deadline, steps)

    original = tmp_path / "audit"
    destination = tmp_path / "recovered"
    with model(respond) as (url, calls, failures):
        monkeypatch.setenv("SCHOLARTRACE_DSH_BASE_URL", url)
        with patch.object(dsh_backend, "_run_turn", interrupt_before_next_turn):
            assert run_audit(PDF, original, config=AuditConfig(backend="dsh")) == 1
        prior = recovery.recover(original)
        assert prior["resumable"] and prior["committed_round"] == 1
        manifest = original / "manifest.json"
        saved = manifest.read_bytes()
        changed = json.loads(saved)
        changed["source_sha256"]["src/deep_research/dsh_backend.py"] = "mismatch"
        manifest.write_text(json.dumps(changed), encoding="utf8")
        before_requests = len(calls)
        with pytest.raises(ValueError, match="source_sha256"):
            recovery.recover(original, destination)
        assert len(calls) == before_requests and not destination.exists()
        manifest.write_bytes(saved)

        result = recovery.recover(original, destination)
        assert result["root_session_id"] == prior["root_session_id"] and result["status"] == "decided"
        assert recovery.recover(original) == prior
        assert not failures and len(calls) == 23
        assert recovery._read(destination / "result.json")["status"] == "completed"
        assert recovery._read(destination / "evidence-trace.json")["root_session_id"] == result["root_session_id"]
