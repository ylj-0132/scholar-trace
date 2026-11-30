import json

import pytest

from deep_research import dsh_backend


@pytest.mark.parametrize("groups", [
    [["problem_definition", "core_contribution"], ["representations_and_components", "method_workflow",
        "key_details_and_assumptions", "matched_resource_efficiency", "stability_and_scope"]],
    ["problem_definition", "core_contribution"],
    [["method_workflow", "method_workflow"]],
    [["unknown"]],
])
def test_dsh_task_validation_explains_how_to_repair_invalid_tags(groups):
    from deep_research.dsh.contract_bridge import validate_task_rubrics

    with pytest.raises(ValueError, match="question [12].*at most two distinct"):
        validate_task_rubrics(groups)
    legal = [["problem_definition", "core_contribution"], []]
    assert validate_task_rubrics(legal) == {"rubric_ids": legal}


def test_model_routing_preserves_default_roles_and_supports_explicit_override(monkeypatch):
    monkeypatch.setattr(dsh_backend, "load_dotenv", lambda: None)
    monkeypatch.setenv("SCHOLARTRACE_DSH_PROTOCOL", "messages")
    monkeypatch.delenv("SCHOLARTRACE_DSH_MODEL", raising=False)
    assert dsh_backend.role_models() == dsh_backend.ROLE_MODELS
    monkeypatch.setenv("SCHOLARTRACE_DSH_MODEL", "fixture")
    assert dsh_backend.role_models() == dict.fromkeys(dsh_backend.ROLE_MODELS, "fixture")


def test_default_gateway_keeps_credentials_paired(monkeypatch):
    for name in ("SCHOLARTRACE_DSH_PROTOCOL", "SCHOLARTRACE_DSH_BASE_URL", "SCHOLARTRACE_DSH_API_KEY",
                 "LITELLM_API_BASE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("OPENAI_API_BASE", "https://original.test/v1")
    monkeypatch.setenv("OPENAI_API_KEY", "original-key")
    assert dsh_backend.gateway_options() == {"base_url": "https://original.test/v1", "api_key": "original-key"}
    assert dsh_backend.dsh_protocol() == "openai-completions"
    monkeypatch.setenv("SCHOLARTRACE_DSH_BASE_URL", "https://other.test")
    with pytest.raises(ValueError, match="SCHOLARTRACE_DSH_API_KEY"):
        dsh_backend.gateway_options()
    monkeypatch.setenv("SCHOLARTRACE_DSH_API_KEY", "other-key")
    assert dsh_backend.gateway_options() == {"base_url": "https://other.test", "api_key": "other-key"}
    assert dsh_backend.dsh_protocol() == "messages"


def test_openai_route_uses_gateway_model_names_and_advertises_images(monkeypatch):
    monkeypatch.setattr(dsh_backend, "load_dotenv", lambda: None)
    monkeypatch.setenv("SCHOLARTRACE_DSH_PROTOCOL", "openai-completions")
    monkeypatch.delenv("SCHOLARTRACE_DSH_MODEL", raising=False)
    models = dsh_backend.role_models()
    route = dsh_backend._openai_adapter("http://localhost/v1", models)["config"]["providers"][dsh_backend._provider()]
    catalog = {entry["id"]: entry["input"] for entry in route["models"]}
    assert route["api"] == "openai-completions"
    assert route["retryPolicy"] == {"mode": "normal", "maxRetries": 1, "retryableCodes": ["TIMEOUT"]}
    assert models["evidence"] == "gpt-5.6-luna"
    assert "image" in catalog[models["evidence"]]
    assert models["master"] == "gpt-5.6-terra"


def test_checkpoint_requires_matching_committed_audit_call():
    state = {"checkpoint_version": 1, "paper_sha256": "paper"}
    call = {"type": "tool/call", "seq": 3, "data": {"name": "audit_action", "callId": "id"}}
    message = {"isError": False, "toolCallId": "id", "content": [{"text": json.dumps(state)}]}
    result = {"type": "tool/result", "seq": 4, "sourceEventSeqs": [3], "data": {"message": message}}
    unrelated = {**result, "sourceEventSeqs": [1]}
    failed = {**result, "data": {"message": {**message, "isError": True}}}
    assert list(dsh_backend._checkpoints([call, unrelated, failed, result], "paper")) == [(result, state)]
    with pytest.raises(ValueError, match="identity mismatch"):
        list(dsh_backend._checkpoints([call, result], "other paper"))


def test_trace_rejects_missing_read_page(tmp_path):
    finding = {"id": "f1", "pages": [1, 2], "session_id": "e", "locator_session_id": "l"}
    state = {"status": "decided", "round": 2, "findings": [finding], "report": {"source_ids": ["f1"]}}
    event = {"seq": 9, "sourceEventSeqs": [8]}
    source = {"finding_id": "f1", "pages": [1, 2], "session_id": "e", "locator_session_id": "l",
              "reads": [{"pages": [1], "call_seq": 2, "result_seq": 3}]}
    trace = {"root_session_id": "root", "round": 2, "status": "decided", "checkpoint_seq": 9,
             "checkpoint_source_seqs": [8], "sources": [source]}
    path = tmp_path / "trace.json"
    path.write_text(json.dumps(trace))
    with pytest.raises(ValueError, match="cited pages"):
        dsh_backend._verify_trace(path, "root", event, state)
    source["reads"].append({"pages": [2], "call_seq": 6, "result_seq": 7})
    path.write_text(json.dumps(trace))
    dsh_backend._verify_trace(path, "root", event, state)


@pytest.mark.parametrize("qualifier", [None, "Verified on the evaluated configuration only."])
def test_final_caveat_comes_from_synthesis_and_keeps_historical_caveat_in_trace(qualifier):
    from deep_research.dsh_result import checkpoint_trace

    finding = {"id": "r1-t1-f1", "question": "Budget?", "pages": [1], "text": "Uses a budget.",
               "evidence": [{"content": "Budget B", "evidence_type": "text", "locator": "p1"}],
               "caveat": "B not found on this page."}
    conclusion = {"text": "The appendix gives B=10000.", "source_finding_ids": [finding["id"]]}
    if qualifier is not None:
        conclusion["caveat"] = qualifier
    state = {"status": "decided", "actions": [], "findings": [finding], "locator_workflows": [],
             "reflections": [], "report": {"report": conclusion["text"], "source_ids": [finding["id"]],
                                          "conclusions": [conclusion]}}
    trace = checkpoint_trace(state, "root", "paper.pdf")
    assert trace["final_judgment"]["key_findings"][0]["caveat"] == (qualifier or "")
    assert trace["findings"][0]["caveat"] == finding["caveat"]


def test_synthesis_resolves_only_current_master_entries_with_explicit_finding_sources():
    from deep_research.dsh.contract_bridge import normalize_report_sources

    findings = [{"id": "f1"}, {"id": "f2"}]
    ledger = {"dimensions": {"method": {"current_entry_ids": ["m1", "unbacked"]}},
              "entries": [{"id": "m1", "source_finding_ids": ["f2", "f1"]},
                          {"id": "unbacked", "source_finding_ids": []},
                          {"id": "old", "source_finding_ids": ["f1"]}]}
    payload = {"source_ids": ["f1"], "conclusions": [
        {"text": "The judgment", "source_finding_ids": ["f1", "m1"]}]}
    normalized = normalize_report_sources(payload, findings, ledger)
    assert normalized["source_ids"] == ["f1", "f2"]
    conclusion = normalized["conclusions"][0]
    assert conclusion["source_finding_ids"] == ["f1", "f2"]
    assert conclusion["source_entry_finding_ids"] == {"m1": ["f2", "f1"]}
    assert payload["conclusions"][0]["source_finding_ids"] == ["f1", "m1"]
    for invalid in ("invented", "unbacked", "old"):
        with pytest.raises(ValueError, match="unknown_conclusion_source"):
            normalize_report_sources({**payload, "conclusions": [{"source_finding_ids": [invalid]}]},
                                     findings, ledger)
