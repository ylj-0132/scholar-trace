from __future__ import annotations

import json
from pathlib import Path

import pytest


def _pdf(path: Path) -> Path:
    path.write_bytes(b"%PDF-1.4\n% fake fixture\n")
    return path


@pytest.mark.parametrize("status", ["decided", "needs_human", "budget_exhausted"])
def test_dsh_terminal_checkpoint_result(monkeypatch, tmp_path, status):
    from deep_research import experiment
    from deep_research import dsh_backend

    paper = _pdf(tmp_path / "paper.pdf")
    output = tmp_path / "audit"
    monkeypatch.setenv("SCHOLARTRACE_DSH_MODEL", "test/model")
    monkeypatch.setattr(experiment, "_role_clients", lambda *_: pytest.fail("unexpected Python call"))
    finding = {"id": "r1-t1-f1", "question": "How?", "text": "Finding.", "pages": [1],
               "evidence": [{"content": "Observation", "evidence_type": "text", "locator": "p. 1"}],
               "caveat": "Small sample.", "session_id": "child"}
    report = {"report": f"Read {tmp_path}/paper.pdf", "source_ids": [finding["id"]],
              "conclusions": [{"text": "Result.", "source_finding_ids": [finding["id"]]}]}
    checkpoint = {"status": status, "round": 2, "findings": [finding], "reflections": [],
                  "actions": [{"round": 2, "action": {
                      "kind": "NEEDS_HUMAN" if status == "needs_human" else "READ_PAPER",
                      "assessment": "Additional data required.", "rubric_updates": [],
                      "detail_updates": [], "rubric_links": []}}],
                  "locator_workflows": [], "report": None if status == "needs_human" else report}
    def run_dsh(paper_path, output_dir, config, digest):
        assert (paper_path, output_dir, digest) == (paper, output, experiment._sha256(paper))
        return checkpoint, "root"
    monkeypatch.setattr(dsh_backend, "run_dsh", run_dsh)
    assert experiment.run_audit(paper, output) == 0
    result = json.loads((output / "result.json").read_bytes())
    manifest = json.loads((output / "manifest.json").read_bytes())
    assert manifest["backend"] == "dsh"
    assert set(manifest["role_models"].values()) == {"test/model"}
    assert result["judgment_status"] == result["trace"]["stop_reason_code"] == status
    assert result["trace"]["dsh_root_session_id"] == "root"
    assert result["trace"]["findings"] == [finding]
    assert result["trace"]["actions"] == checkpoint["actions"]
    judgment = result["trace"]["final_judgment"]
    if status == "needs_human":
        assert judgment is None
        assert result["trace"]["assessment"] == "Additional data required."
    else:
        assert "<PAPER_ROOT>" in judgment["assessment"]
        assert judgment["key_findings"][0]["evidence"] == finding["evidence"]


def test_dsh_missing_endpoint_records_failed_backend_without_python_fallback(monkeypatch, tmp_path):
    from deep_research import experiment

    monkeypatch.delenv("SCHOLARTRACE_DSH_MODEL", raising=False)
    monkeypatch.setenv("SCHOLARTRACE_DSH_BASE_URL", "")
    monkeypatch.setenv("SCHOLARTRACE_DSH_API_KEY", "dedicated-key")
    monkeypatch.setenv("SCHOLARTRACE_DSH_PROTOCOL", "messages")
    monkeypatch.setattr(experiment, "_role_clients", lambda *_: pytest.fail("unexpected Python call"))
    output = tmp_path / "audit"
    assert experiment.run_audit(_pdf(tmp_path / "p.pdf"), output, config=experiment.AuditConfig(backend="dsh")) == 1
    manifest = json.loads((output / "manifest.json").read_bytes())
    assert manifest["backend"] == "dsh" and manifest["status"] == "failed"
    assert manifest["role_models"] == experiment.ROLE_MODELS
    assert "SCHOLARTRACE_DSH_BASE_URL" in json.loads((output / "result.json").read_bytes())["error"]


def test_dsh_injected_python_client_cannot_launch_a_native_run(tmp_path, monkeypatch):
    from deep_research import dsh_backend, experiment

    monkeypatch.setattr(dsh_backend, "run_dsh", lambda *_: pytest.fail("unexpected DSH run"))
    output = tmp_path / "audit"
    assert experiment.run_audit(_pdf(tmp_path / "p.pdf"), output, client=object(),
                                config=experiment.AuditConfig(backend="dsh")) == 1
    assert "Injected Python clients" in json.loads((output / "result.json").read_bytes())["error"]


def test_dsh_report_requires_actual_conclusions():
    from deep_research.dsh_result import checkpoint_trace

    state = {"status": "decided", "findings": [{"id": "r1-t1-f1"}],
             "report": {"report": "Assessment.", "source_ids": ["r1-t1-f1"]}}
    with pytest.raises(ValueError, match="conclusions"):
        checkpoint_trace(state, "root", "paper.pdf")


def test_dsh_projects_native_action_and_worker_context():
    from deep_research.dsh_result import checkpoint_trace

    action = {"kind": "READ_PAPER_AND_REFLECT", "assessment": None, "rubric_updates": [],
              "rubric_links": [], "detail_updates": [], "questions": ["Read?", "Compare?"],
              "taskRubrics": [[], ["claim"]], "related_finding_ids": [[], ["r1-t1-f1"]],
              "focus": "Resolve conflict", "reflection_finding_ids": ["r1-t1-f1"]}
    finding = {"id": "r2-t2-f1", "question": "Compare?", "pages": [2], "read_pages": [1, 2],
               "text": "Finding", "evidence": [{"content": "Quote", "evidence_type": "text",
               "locator": "p2"}], "caveat": ""}
    reflection = {"trigger": "master_requested", "reflection_memo": "Observation.",
                  "context_mode": "rubric-union", "context_finding_ids": [],
                  "reflected_finding_ids": ["r1-t1-f1"], "available_after_round": 2, "session_id": "ref"}
    state = {"status": "needs_human", "findings": [finding], "reflections": [reflection],
             "actions": [{"round": 2, "action": action}], "locator_workflows": []}
    trace = checkpoint_trace(state, "root", "paper.pdf")
    step = trace["steps"][0]
    assert step["action"]["reflection_focus"] == "Resolve conflict"
    assert step["action"]["tasks"][0]["independent_read"]
    task = step["action"]["tasks"][1]
    assert task["related_finding_ids"] == ("r1-t1-f1",)
    assert step["results"][0]["task"] == task
    assert step["results"][0]["pages_read"] == (1, 2)
    assert "Finding" in step["results"][0]["finding"]
    assert "content_warnings" in trace["reflection_reports"][0]
    assert trace["reflection_reports"][0]["session_id"] == "ref"
    assert trace["rubric_content"]["dimensions"]


class _SafeTrace:
    assessment = "The claim is bounded by the paper evidence."
    outcome = "DECIDE"
    error = None

    def to_json(self) -> str:
        return json.dumps(
            {
                "source_document": "paper.pdf",
                "assessment": self.assessment,
                "outcome": self.outcome,
                "model_calls": [],
            }
        )


class _UnsafeTrace(_SafeTrace):
    def __init__(self, unsafe_value: str) -> None:
        self.unsafe_value = unsafe_value

    def to_json(self) -> str:
        return json.dumps(
            {
                "source_document": "paper.pdf",
                "assessment": self.assessment,
                "outcome": self.outcome,
                "model_calls": [],
                "unsafe_value": self.unsafe_value,
            }
        )


def test_run_audit_rejects_missing_or_non_pdf_before_client_construction(
    monkeypatch, tmp_path: Path
) -> None:
    from deep_research import experiment

    constructed: list[str] = []
    monkeypatch.setattr(
        experiment,
        "LLMClient",
        lambda model, **_kwargs: constructed.append(model),
    )

    assert experiment.run_audit(tmp_path / "missing.pdf", tmp_path / "missing-output") == 1
    non_pdf = tmp_path / "paper.txt"
    non_pdf.write_text("not a PDF", encoding="utf-8")
    assert experiment.run_audit(non_pdf, tmp_path / "text-output") == 1
    assert constructed == []


def test_run_audit_refuses_existing_output_before_client_construction(
    monkeypatch, tmp_path: Path
) -> None:
    from deep_research import experiment

    constructed: list[str] = []
    monkeypatch.setattr(
        experiment,
        "LLMClient",
        lambda model, **_kwargs: constructed.append(model),
    )
    output_dir = tmp_path / "existing-output"
    output_dir.mkdir()

    assert experiment.run_audit(_pdf(tmp_path / "paper.pdf"), output_dir) == 1
    assert constructed == []


@pytest.mark.parametrize("mode", ["unknown", "rubric-focused", "rubric-routing"])
def test_invalid_reflection_context_is_rejected_before_output_creation(tmp_path: Path, monkeypatch, mode: str) -> None:
    from deep_research import experiment
    monkeypatch.setattr(experiment, "_role_clients", lambda *_: pytest.fail("must not construct clients"))
    output = tmp_path / "invalid-mode"
    assert experiment.run_audit(
        _pdf(tmp_path / "paper.pdf"), output,
        config=experiment.AuditConfig(reflection_context_mode=mode),
    ) == 1
    assert not output.exists()


def test_run_audit_fake_execution_writes_safe_create_once_outputs(
    monkeypatch, tmp_path: Path
) -> None:
    from deep_research import experiment

    constructed: list[str] = []
    captured: dict[str, object] = {}

    class _FakeClient:
        def __init__(self, model: str, **_kwargs: object) -> None:
            self.model = model
            constructed.append(model)

    def fake_run_local_paper_agent(**kwargs: object) -> _SafeTrace:
        captured.update(kwargs)
        return _SafeTrace()

    monkeypatch.setattr(experiment, "LLMClient", _FakeClient)
    monkeypatch.setattr(experiment, "run_local_paper_agent", fake_run_local_paper_agent)
    monkeypatch.setattr(experiment, "llm_api_key", lambda: "secret-key")
    output_dir = tmp_path / "audit-output"

    assert experiment.run_audit(_pdf(tmp_path / "paper.pdf"), output_dir,
                                config=experiment.AuditConfig(backend="python")) == 0
    assert constructed == list(experiment.ROLE_MODELS.values())
    assert captured["require_method_review"] is True
    assert captured["max_rounds"] == 5
    assert captured["max_reflections"] == 2
    assert captured["reflection_context_mode"] == "rubric-union"
    assert captured["worker_parallelism"] == 2
    assert captured["worker_context_mode"] == "selected-context"
    assert captured["master_context_mode"] == "incremental-with-evidence"
    assert captured["paper_context_mode"] == "master-overview-history-only"
    assert captured["worker_role_mode"] == "legacy"
    assert set(captured["role_llms"]) == set(experiment.ROLE_MODELS)

    manifest = json.loads((output_dir / "manifest.json").read_text(encoding="utf-8"))
    result = json.loads((output_dir / "result.json").read_text(encoding="utf-8"))
    progress = json.loads((output_dir / "progress.json").read_text(encoding="utf-8"))
    assert manifest["role_models"] == experiment.ROLE_MODELS
    assert manifest["prompt_versions"]["master"] == "master-v30-complementary-evidence"
    assert manifest["prompt_versions"]["locator"] == "locator-v9-reading-rubric"
    assert manifest["prompt_versions"]["evidence"] == "evidence-v18-traceable-context"
    assert manifest["prompt_versions"]["reflection"] == "reflection-v15-unconfirmed-scope"
    assert manifest["investigation_target"] == captured["investigation_target"] == experiment.INVESTIGATION_TARGET
    assert manifest["reflection_policy"] == "post-method-model-and-master-requested"
    assert manifest["action_policy"] == "read-reflect-independent-batch-v1"
    assert manifest["prompt_versions"]["synthesis"] == "synthesis-v18-accessible-method"
    assert manifest["reflection_context_mode"] == "rubric-union"
    assert manifest["master_context_mode"] == captured["master_context_mode"] == "incremental-with-evidence"
    assert manifest["finding_provenance"] == "worker-id-method-and-judgment-v2"
    assert manifest["rubric_version"] == "paper-reading-12-v1"
    assert manifest["rubric_content_version"] == "rubric-content-v3-advisory"
    assert manifest["detail_retention_policy"] == "persistent-details-human-advisory-v2"
    assert manifest["method_review_policy"] == "required-before-decide-v1"
    assert manifest["report_contract"] == "method-understanding-and-judgment-v1"
    assert "synthesis_comparison_attribution_revision" not in manifest
    assert manifest["paper_sha256"] == experiment._sha256(tmp_path / "paper.pdf")
    assert {
        "src/deep_research/experiment.py",
        "src/deep_research/paper_agent_runtime.py",
        "src/deep_research/paper_agent.py",
        "src/deep_research/paper_understanding.py",
        "src/deep_research/rubric_content.py",
        "src/deep_research/rubric_details.py",
    } <= set(manifest["source_sha256"])
    assert manifest["status"] == "completed"
    assert result["status"] == "completed"
    assert progress["status"] == "completed"
    serialized = json.dumps({"manifest": manifest, "result": result, "progress": progress})
    assert "secret-key" not in serialized
    assert "data:image" not in serialized
    assert str(tmp_path.resolve()) not in serialized
    assert experiment.run_audit(_pdf(tmp_path / "paper.pdf"), output_dir) == 1


def test_safety_scan_allows_public_urls_but_rejects_posix_absolute_paths() -> None:
    from deep_research import experiment

    assert not experiment._has_unsafe_text("see https://github.com/org/repo for code")
    assert experiment._has_unsafe_text("read /home/researcher/private/paper.pdf")


def test_run_audit_failure_does_not_mutate_shared_runtime_configuration(
    monkeypatch, tmp_path: Path
) -> None:
    from deep_research import experiment
    from deep_research import paper_agent_runtime

    original_config = experiment.DEFAULT_AUDIT_CONFIG
    original_role_models = dict(experiment.ROLE_MODELS)
    original_runtime_modes = (
        set(paper_agent_runtime.MASTER_CONTEXT_MODES),
        set(paper_agent_runtime.PAPER_CONTEXT_MODES),
    )

    class _FakeClient:
        def __init__(self, model: str, **_kwargs: object) -> None:
            self.model = model

    def fake_run_local_paper_agent(**_kwargs: object) -> _SafeTrace:
        raise RuntimeError("fake runtime failure")

    monkeypatch.setattr(experiment, "LLMClient", _FakeClient)
    monkeypatch.setattr(experiment, "run_local_paper_agent", fake_run_local_paper_agent)

    output_dir = tmp_path / "failed-output"
    assert experiment.run_audit(_pdf(tmp_path / "paper.pdf"), output_dir,
                                config=experiment.AuditConfig(backend="python")) == 1
    assert experiment.DEFAULT_AUDIT_CONFIG == original_config
    assert experiment.ROLE_MODELS == original_role_models
    assert (
        set(paper_agent_runtime.MASTER_CONTEXT_MODES),
        set(paper_agent_runtime.PAPER_CONTEXT_MODES),
    ) == original_runtime_modes
    assert json.loads((output_dir / "result.json").read_text(encoding="utf-8"))["status"] == "failed"
    assert json.loads((output_dir / "progress.json").read_text(encoding="utf-8"))["status"] == "failed"


@pytest.mark.parametrize(
    "benign_value",
    (
        "A" * 256,
        "/workspace/ReMe/config.json",
        r"C:\published\ReMe\config.json",
    ),
)
def test_run_audit_preserves_benign_paths_and_long_strings(
    monkeypatch, tmp_path: Path, benign_value: str
) -> None:
    from deep_research import experiment

    class _FakeClient:
        def __init__(self, model: str, **_kwargs: object) -> None:
            self.model = model

    monkeypatch.setattr(experiment, "LLMClient", _FakeClient)
    monkeypatch.setattr(experiment, "llm_api_key", lambda: None)
    monkeypatch.setattr(
        experiment,
        "run_local_paper_agent",
        lambda **_kwargs: _UnsafeTrace(benign_value),
    )
    output_dir = tmp_path / "benign-output"

    assert experiment.run_audit(_pdf(tmp_path / "paper.pdf"), output_dir, client=object()) == 0
    result = json.loads((output_dir / "result.json").read_text(encoding="utf-8"))
    assert result["status"] == "completed"
    assert result["trace"]["unsafe_value"] == benign_value
    assert result["serialization_warnings"] == []


def test_run_audit_redacts_known_sensitive_output_and_records_warnings(
    monkeypatch, tmp_path: Path
) -> None:
    from deep_research import experiment

    class _FakeClient:
        def __init__(self, model: str, **_kwargs: object) -> None:
            self.model = model

    secret = "configured-secret"
    sensitive_value = (
        f"{tmp_path.resolve()}/private.json {secret} "
        "data:image/png;base64,iVBORw0KGgo" + "A" * 256
    )
    monkeypatch.setattr(experiment, "LLMClient", _FakeClient)
    monkeypatch.setattr(experiment, "llm_api_key", lambda: secret)
    monkeypatch.setattr(
        experiment,
        "run_local_paper_agent",
        lambda **_kwargs: _UnsafeTrace(sensitive_value),
    )
    output_dir = tmp_path / "sanitized-output"

    assert experiment.run_audit(_pdf(tmp_path / "paper.pdf"), output_dir,
                                config=experiment.AuditConfig(backend="python")) == 0
    result_text = (output_dir / "result.json").read_text(encoding="utf-8")
    result = json.loads(result_text)
    assert result["status"] == "completed"
    assert str(tmp_path.resolve()) not in result_text
    assert secret not in result_text
    assert "data:image" not in result_text
    assert result["trace"]["unsafe_value"] == (
        "<PAPER_ROOT>/private.json [REDACTED] [REDACTED_IMAGE_DATA]"
    )
    assert result["serialization_warnings"] == [
        "api_key_redacted",
        "image_data_redacted",
        "paper_root_redacted",
    ]
