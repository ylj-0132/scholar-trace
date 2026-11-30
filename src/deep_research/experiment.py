"""Supported create-once local-PDF paper audit entry point."""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from .config import llm_api_base, llm_api_key, llm_request_timeout
from .llm import LLMClient, PROMPT_LAYOUT_VERSIONS
from .paper_agent_runtime import PROMPT_LAYOUTS, REFLECTION_CONTEXT_MODES, run_local_paper_agent


@dataclass(frozen=True)
class AuditConfig:
    worker_parallelism: int = 2
    reflection_context_mode: str = "rubric-union"
    prompt_layout: str = "standard"
    backend: str = "dsh"


DEFAULT_AUDIT_CONFIG = AuditConfig()

ROLE_MODELS = {
    "master": "openai/gpt-5.6-terra",
    "reflection": "openai/gpt-5.6-terra",
    "locator": "openai/gpt-5.6-luna",
    "evidence": "openai/gpt-5.6-luna",
    "synthesis": "openai/gpt-5.6-luna",
}
PROMPT_VERSIONS = {
    "master": "master-v30-complementary-evidence",
    "locator": "locator-v9-reading-rubric",
    "reflection": "reflection-v15-unconfirmed-scope",
    "evidence": "evidence-v18-traceable-context",
    "synthesis": "synthesis-v18-accessible-method",
}
INVESTIGATION_TARGET = (
    "Explain the whole paper method to another reader: problem and inputs/outputs, "
    "core idea and motivation, representations and module roles, complete workflow, "
    "essential details and operating conditions, and a grounded worked example or an "
    "explicit gap. Alongside this explanation, audit the paper's own research problem, claimed contributions, mechanisms and "
    "experimental evidence. Reconstruct the information flow, component roles, runtime "
    "access paths, operational bounds and costs relevant to those claims. Determine which claims are "
    "directly supported by the method, appendices, ablations, and held-out experiments; "
    "identify missing implementation details, experimental confounders, and inferences "
    "beyond the evidence. Distinguish paper facts, reasonable inferences, and information "
    "the paper does not specify. Investigate cross-task learning or continual improvement "
    "only when the paper explicitly claims those capabilities; do not require persistent "
    "learning, credit assignment or other unrelated engineering features merely to fill a rubric."
)

_UNSAFE_PATH_RE = re.compile(r"(?:(?<![A-Za-z0-9])[A-Za-z]:[\\/]+|file://)", re.IGNORECASE)
_POSIX_ABSOLUTE_PATH_RE = re.compile(r"(?<![A-Za-z0-9:/])/[^/\s]+(?:/[^/\s]+)+")
_UNC_PATH_RE = re.compile(r"\\\\[^\\/\s]+\\")
_BARE_BASE64_RE = re.compile(r"(?<![A-Za-z0-9+/])[A-Za-z0-9+/]{256,}={0,2}(?![A-Za-z0-9+/=])")
_IMAGE_BASE64_RE = re.compile(
    r"(?:iVBORw0KGgo|/9j/|R0lGOD|Qk|UklGR|SUkq|TU0AK)[A-Za-z0-9+/]{8,}={0,2}"
)
_DATA_IMAGE_RE = re.compile(
    r"data:image/[^;,\s]+;base64,[A-Za-z0-9+/]+={0,2}", re.IGNORECASE
)


def run_audit(
    paper_path: Path,
    output_dir: Path,
    *,
    config: AuditConfig | None = None,
    client: object | None = None,
) -> int:
    """Run a DSH audit by default. An injected client selects the Python runtime."""

    if config is None:
        config = DEFAULT_AUDIT_CONFIG if client is None else AuditConfig(backend="python")
    paper_path = Path(paper_path)
    output_dir = Path(output_dir)
    if not paper_path.is_file() or paper_path.suffix.casefold() != ".pdf":
        return 1
    if config.backend not in {"dsh", "python"}:
        return 1
    if not 1 <= config.worker_parallelism <= 4 or output_dir.exists():
        return 1
    if config.reflection_context_mode not in REFLECTION_CONTEXT_MODES:
        return 1
    if config.prompt_layout not in PROMPT_LAYOUTS:
        return 1

    try:
        output_dir.mkdir(parents=True, exist_ok=False)
    except OSError:
        return 1

    api_keys: tuple[str, ...] = ()
    manifest = {"schema_version": "local-audit-v1", "paper": paper_path.name, "backend": config.backend}
    try:
        manifest = _manifest(paper_path, config)
        _write_new_json(output_dir / "manifest.json", manifest)
        _write_json(output_dir / "progress.json", _progress("running"))
        started = time.perf_counter()
        if config.backend == "dsh":
            api_keys = tuple(filter(None, (os.getenv("SCHOLARTRACE_DSH_API_KEY"), os.getenv("OPENAI_API_KEY"))))
            if client is not None:
                raise ValueError("Injected Python clients are incompatible with the DSH backend")
            from .dsh_backend import run_dsh
            from .dsh_result import checkpoint_trace

            checkpoint, root_id = run_dsh(paper_path, output_dir, config, manifest["paper_sha256"])
            trace_payload = checkpoint_trace(checkpoint, root_id, paper_path.name)
            judgment_status = checkpoint["status"]
        else:
            role_llms, api_keys = _role_clients(client)
            trace = run_local_paper_agent(
                require_method_review=True,
                pdf_path=paper_path,
                llm=role_llms["master"],
                role_llms=role_llms,
                max_rounds=5,
                worker_parallelism=config.worker_parallelism,
                max_reflections=2,
                reflection_context_mode=config.reflection_context_mode,
                prompt_layout=config.prompt_layout,
                worker_context_mode="selected-context",
                worker_role_mode="legacy",
                master_context_mode="incremental-with-evidence",
                paper_context_mode="master-overview-history-only",
                investigation_target=INVESTIGATION_TARGET,
            )
            trace_payload = json.loads(trace.to_json())
            judgment_status = _judgment_status(trace)
        result = {
            "status": "completed",
            "judgment_status": judgment_status,
            "paper": paper_path.name,
            "wall_seconds": time.perf_counter() - started,
            "trace": trace_payload,
        }
        sanitized_result, serialization_warnings = _sanitize_audit_payload(
            result, paper_path.parent, api_keys
        )
        assert isinstance(sanitized_result, dict)
        result = sanitized_result
        result["serialization_warnings"] = serialization_warnings
    except Exception as exc:
        error = _safe_error(str(exc), paper_path.parent, api_keys)
        _write_new_json(
            output_dir / "result.json",
            {"status": "failed", "paper": paper_path.name, "error": error},
        )
        _write_json(output_dir / "progress.json", _progress("failed"))
        _write_json(output_dir / "manifest.json", {**manifest, "status": "failed"})
        return 1

    _write_new_json(output_dir / "result.json", result)
    _write_json(output_dir / "progress.json", _progress("completed"))
    _write_json(output_dir / "manifest.json", {**manifest, "status": "completed"})
    return 0


def _role_clients(client: object | None) -> tuple[dict[str, object], tuple[str, ...]]:
    if client is not None:
        return {role: client for role in ROLE_MODELS}, ()
    clients: dict[str, object] = {}
    keys: list[str] = []
    for role, model in ROLE_MODELS.items():
        api_key = llm_api_key()
        if api_key:
            keys.append(api_key)
        clients[role] = LLMClient(
            model,
            api_key=api_key,
            api_base=llm_api_base(),
            request_timeout=llm_request_timeout(),
            max_retries=1,
            temperature=1.0,
            allow_json_repair=False,
        )
    return clients, tuple(keys)


def _manifest(paper_path: Path, config: AuditConfig) -> dict[str, object]:
    sources = _reproducibility_sources()
    common = {
        "schema_version": "local-audit-v1",
        "backend": config.backend,
        "status": "pending",
        "paper": paper_path.name,
        "paper_sha256": _sha256(paper_path),
        "adaptive_max_rounds": 5,
        "max_reflections": 2,
        "worker_parallelism": config.worker_parallelism,
        "reflection_context_mode": config.reflection_context_mode,
        "prompt_layout": config.prompt_layout,
    }
    if config.backend == "dsh":
        from .dsh_backend import SDK_VERSION, dsh_protocol, role_models

        package_dir = Path(__file__).parent
        for path in [
            package_dir / "dsh_backend.py", package_dir / "dsh_result.py", package_dir / "dsh_recovery.py",
            *sorted((package_dir / "dsh").glob("*.mjs")),
            *sorted((package_dir / "dsh").glob("*.py")),
        ]:
            sources[f"src/deep_research/{path.relative_to(package_dir).as_posix()}"] = path
        return {
            **common,
            "role_models": role_models(),
            "dsh_protocol": dsh_protocol(),
            "required_sdk_version": SDK_VERSION,
            "investigation_target": INVESTIGATION_TARGET,
            "checkpoint_version": 1,
            "source_sha256": {name: _sha256(path) for name, path in sources.items()},
        }
    return {
        **common,
        "role_models": dict(ROLE_MODELS),
        "prompt_versions": dict(PROMPT_VERSIONS),
        "reflection_policy": "post-method-model-and-master-requested",
        "action_policy": "read-reflect-independent-batch-v1",
        "investigation_target": INVESTIGATION_TARGET,
        "prompt_layout_version": PROMPT_LAYOUT_VERSIONS[config.prompt_layout],
        "finding_provenance": "worker-id-method-and-judgment-v2",
        "rubric_version": "paper-reading-12-v1",
        "rubric_content_version": "rubric-content-v3-advisory",
        "method_review_policy": "required-before-decide-v1",
        "detail_retention_policy": "persistent-details-human-advisory-v2",
        "report_contract": "method-understanding-and-judgment-v1",
        "worker_context_mode": "selected-context",
        "worker_role_mode": "legacy",
        "master_context_mode": "incremental-with-evidence",
        "paper_context_mode": "master-overview-history-only",
        "source_sha256": {
            relative_path: _sha256(path)
            for relative_path, path in sources.items()
        },
    }


def _progress(status: str) -> dict[str, str]:
    return {"schema_version": "local-audit-progress-v1", "status": status, "updated_at": datetime.now(timezone.utc).isoformat()}


def _judgment_status(trace: object) -> str:
    if getattr(trace, "error", None):
        return "unavailable"
    if getattr(trace, "outcome", None) == "DECIDE" and getattr(trace, "assessment", None):
        return "decided"
    if getattr(trace, "outcome", None) == "NEEDS_HUMAN":
        return "needs_human"
    return "unavailable"


def _sanitize_audit_payload(
    payload: object, project_root: Path, api_keys: tuple[str, ...]
) -> tuple[object, list[str]]:
    warnings: set[str] = set()
    root = str(project_root.resolve())

    def sanitize_text(text: str) -> str:
        for root_variant in {root, root.replace("\\", "/")}:
            redacted = re.sub(
                re.escape(root_variant), "<PAPER_ROOT>", text, flags=re.IGNORECASE
            )
            if redacted != text:
                text = redacted
                warnings.add("paper_root_redacted")
        for api_key in api_keys:
            if api_key and api_key in text:
                text = text.replace(api_key, "[REDACTED]")
                warnings.add("api_key_redacted")
        redacted = _DATA_IMAGE_RE.sub("[REDACTED_IMAGE_DATA]", text)
        redacted = _IMAGE_BASE64_RE.sub("[REDACTED_IMAGE_DATA]", redacted)
        if redacted != text:
            warnings.add("image_data_redacted")
        return redacted

    def sanitize(value: object) -> object:
        if isinstance(value, str):
            return sanitize_text(value)
        if isinstance(value, dict):
            return {sanitize_text(str(key)): sanitize(child) for key, child in value.items()}
        if isinstance(value, (list, tuple)):
            return [sanitize(child) for child in value]
        return value

    return sanitize(payload), sorted(warnings)


def _safe_error(text: str, project_root: Path, api_keys: tuple[str, ...]) -> str:
    root = str(project_root.resolve())
    if (
        "data:image" in text.casefold()
        or root in text
        or _has_unsafe_text(text)
        or any(key in text for key in api_keys)
    ):
        return "unsafe error content [REDACTED]"
    if text == "unsafe trace serialization":
        return "unsafe error content [REDACTED]"
    return text or "audit failed"


def _has_unsafe_content(value: object) -> bool:
    if isinstance(value, dict):
        return any(_has_unsafe_text(key) or _has_unsafe_content(child) for key, child in value.items())
    if isinstance(value, (list, tuple)):
        return any(_has_unsafe_content(child) for child in value)
    return isinstance(value, str) and _has_unsafe_text(value)


def _has_unsafe_text(text: str) -> bool:
    return bool(
        _UNSAFE_PATH_RE.search(text)
        or _POSIX_ABSOLUTE_PATH_RE.search(text)
        or _UNC_PATH_RE.search(text)
        or _BARE_BASE64_RE.search(text)
        or _IMAGE_BASE64_RE.search(text)
    )


def _reproducibility_sources() -> dict[str, Path]:
    package_dir = Path(__file__).parent
    return {
        "src/deep_research/experiment.py": package_dir / "experiment.py",
        "src/deep_research/paper_agent_runtime.py": package_dir / "paper_agent_runtime.py",
        "src/deep_research/paper_agent.py": package_dir / "paper_agent.py",
        "src/deep_research/paper_understanding.py": package_dir / "paper_understanding.py",
        "src/deep_research/rubric_content.py": package_dir / "rubric_content.py",
        "src/deep_research/rubric_details.py": package_dir / "rubric_details.py",
        "src/deep_research/paper_reading.py": package_dir / "paper_reading.py",
        "src/deep_research/llm.py": package_dir / "llm.py",
        "src/deep_research/config.py": package_dir / "config.py",
    }


def _sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _write_new_json(path: Path, payload: dict[str, object]) -> None:
    with path.open("x", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)


def _write_json(path: Path, payload: dict[str, object]) -> None:
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, suffix=".tmp", delete=False
    ) as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.flush()
        os.fsync(handle.fileno())
        temporary = Path(handle.name)
    os.replace(temporary, path)
