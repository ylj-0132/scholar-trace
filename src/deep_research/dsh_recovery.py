"""Inspect persisted DSH checkpoints or resume a clean boundary into a fresh output."""

from __future__ import annotations

import argparse
from contextlib import contextmanager, nullcontext
from importlib.metadata import version
import json
import os
from pathlib import Path
import shutil
import stat
from time import monotonic

from .dsh_backend import MAX_MODEL_STEPS, MAX_ROUNDS, _checkpoints, _execute_dsh, _overlay, role_models
from .dsh_result import checkpoint_trace
from .experiment import (
    AuditConfig, _manifest, _progress, _safe_error, _sanitize_audit_payload,
    _write_json, _write_new_json,
)
from .paper_reading import extract_pdf_pages


@contextmanager
def run_lock(output, *, inspect=False):
    """The OS releases this lock on process exit, including abrupt termination."""
    path = output / ".dsh-run.lock"
    with path.open("rb" if inspect else "x+b") as stream:
        if not inspect:
            stream.write(b"1")
            stream.flush()
        stream.seek(0)
        try:
            if os.name == "nt":
                import msvcrt

                mode = msvcrt.LK_NBRLCK if inspect else msvcrt.LK_NBLCK
                msvcrt.locking(stream.fileno(), mode, 1)
            else:
                import fcntl

                mode = fcntl.LOCK_SH if inspect else fcntl.LOCK_EX
                fcntl.flock(stream, mode | fcntl.LOCK_NB)
        except OSError as exc:
            raise ValueError("The audit process is still active") from exc
        yield


def _read(path):
    return json.loads(path.read_text(encoding="utf8"))


def _plugin(overlay):
    plugins = [p["config"] for entry in overlay for p in entry.get("insert", [])
               if p.get("id") == "scholartrace"]
    if len(plugins) != 1:
        raise ValueError("Ambiguous DSH overlay")
    return plugins[0]


def _inspect(source, manifest, overlay):
    plugin = _plugin(overlay)
    root_id = plugin["rootId"]
    if manifest["backend"] != "dsh" or manifest["paper_sha256"] != plugin["paperSha256"]:
        raise ValueError("The manifest and DSH overlay disagree")
    root_header = None
    calls = {}
    pending = {}
    committed = 0
    status = None
    checkpoint_seq = None
    last_root_event = None
    boundary = False
    tree_steps = 0
    child_ids = set()
    referenced = set()
    children_complete = True
    truncated = False
    for log in (source / "dsh" / "sessions").rglob("session.v4.jsonl"):
        with log.open(encoding="utf8") as stream:
            header = json.loads(next(stream))
            session_id = header["id"]
            if header["type"] != "session" or header["version"] != 4 or session_id != log.parent.name:
                raise ValueError("Malformed native session header")
            root = session_id == root_id
            if root:
                if root_header or header.get("parentSession"):
                    raise ValueError("Ambiguous root session")
                root_header = header
            else:
                if header.get("parentSession") != root_id or session_id in child_ids:
                    raise ValueError("Ambiguous child session")
                child_ids.add(session_id)
            last_event = None
            last_seq = -1
            for line in stream:
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    if line.endswith("\n") or stream.read(1):
                        raise
                    truncated = True
                    break
                kind = event["type"]
                if event["seq"] <= last_seq:
                    raise ValueError("Ambiguous native event sequence")
                last_seq = event["seq"]
                last_event = event
                tree_steps += kind == "step/start"
                if not root:
                    continue
                if kind == "turn/start":
                    boundary = False
                if kind == "tool/call" and event["data"]["name"] == "audit_action":
                    seq = event["seq"]
                    calls[seq] = event
                    pending[seq] = event["data"]["callId"]
                if kind == "tool/result":
                    related = [calls[s] for s in event.get("sourceEventSeqs", []) if s in calls]
                    if len(related) > 1:
                        raise ValueError("Ambiguous checkpoint references")
                    for _, state in _checkpoints([*related, event], manifest["paper_sha256"]):
                        seq = related[0]["seq"]
                        if pending.pop(seq, None) is None or status not in (None, "running"):
                            raise ValueError("Ambiguous checkpoint history")
                        committed += 1
                        if state["round"] != committed or committed > MAX_ROUNDS:
                            raise ValueError("Inconsistent checkpoint sequence")
                        status = state["status"]
                        if status not in {"running", "decided", "budget_exhausted", "needs_human"}:
                            raise ValueError("Invalid checkpoint status")
                        checkpoint_seq = event["seq"]
                        boundary = True
                        referenced = {f[k] for f in state["findings"] for k in ("session_id", "locator_session_id")}
                        referenced.update(r["session_id"] for r in state["reflections"])
                        if state.get("report"):
                            referenced.add(state["report"]["session_id"])
            if root:
                last_root_event = last_event
            else:
                children_complete &= _completed_turn(last_event)
    if not root_header:
        raise ValueError("Missing native root session")
    clean = (not truncated and boundary and _completed_turn(last_root_event) and not pending and children_complete
             and child_ids == referenced and 0 < committed < MAX_ROUNDS and tree_steps < MAX_MODEL_STEPS)
    terminal = status in {"decided", "budget_exhausted", "needs_human"}
    resumable = bool(clean and status == "running")
    advice = ("Use --resume-to NEW_OUTPUT to continue this checkpoint." if resumable else
              "Inspect the terminal checkpoint and report." if terminal else
              "Preserve the session logs. Start a fresh audit in a new output directory.")
    return {
        "root_session_id": root_id, "committed_round": committed, "status": status,
        "checkpoint_seq": checkpoint_seq, "unfinished_actions": list(pending.values()),
        "truncated_event": truncated,
        "resumable": resumable, "operator_action": advice,
    }, root_header["cwd"], tree_steps


def _completed_turn(event):
    return bool(event and event["type"] == "turn/end" and event["data"]["reason"]["kind"] == "completed")


def _copy_store(source, destination):
    # Copy only native data, never executable profiles or persisted runtime patches.
    for name in ("sessions", "attachments"):
        path = source / name
        if not path.exists() and name == "attachments":
            continue
        if not path.is_dir() or any(p.is_symlink() or
                                    getattr(p.lstat(), "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
                                    for p in (source, path, *path.rglob("*"))):
            raise ValueError("Invalid DSH storage directory")
        shutil.copytree(path, destination / name)


def recover(source, destination=None, paper=None):
    source = Path(source).resolve()
    lockable = (source / ".dsh-run.lock").is_file()
    with run_lock(source, inspect=True) if lockable else nullcontext():
        manifest = _read(source / "manifest.json")
        overlay = _read(source / "audit.yml")
        diagnosis, cwd, steps = _inspect(source, manifest, overlay)
        if diagnosis["resumable"] and (
            manifest.get("status") == "completed" or
            ((source / "result.json").exists() and _read(source / "result.json").get("status") == "completed")
        ):
            diagnosis.update(resumable=False,
                             operator_action="The public result and native checkpoint disagree. Inspect both records.")
        if not lockable:
            diagnosis.update(resumable=False,
                             operator_action="The source has no run lock. Start a fresh audit in a new output directory.")
        if destination is None:
            return diagnosis
        if not diagnosis["resumable"]:
            raise ValueError(diagnosis["operator_action"])
        destination = Path(destination).resolve()
        if destination == source or source in destination.parents or destination.exists():
            raise ValueError("Choose a new output directory outside the source audit")
        plugin = _plugin(overlay)
        pdf = Path(paper or plugin["pdf"]).resolve()
        config = AuditConfig(backend="dsh", worker_parallelism=manifest["worker_parallelism"],
                             reflection_context_mode=manifest["reflection_context_mode"],
                             prompt_layout=manifest["prompt_layout"])
        expected = _manifest(pdf, config)
        for key, value in expected.items():
            if key != "status" and value != manifest.get(key):
                raise ValueError(f"Recovery manifest mismatch for {key}")
        if version("deepseek-harness-sdk") != expected["required_sdk_version"]:
            raise ValueError("Installed SDK version differs from the source audit")
        expected_overlay = _overlay(diagnosis["root_session_id"], Path(plugin["pdf"]), expected["paper_sha256"],
                                    source / "evidence-trace.json", extract_pdf_pages(pdf), config, role_models())
        # The native runtime executes a newly generated overlay in the destination.
        if json.loads(json.dumps(expected_overlay)) != overlay:
            raise ValueError("Recovery overlay differs from the installed audit configuration")
        destination.mkdir(parents=True)
        _write_new_json(destination / "manifest.json", expected)
        _write_json(destination / "progress.json", _progress("running"))
        try:
            _copy_store(source / "dsh", destination / "dsh")
        except Exception:
            _write_json(destination / "progress.json", _progress("failed"))
            _write_json(destination / "manifest.json", {**expected, "status": "failed"})
            raise

    keys = tuple(filter(None, (os.getenv("SCHOLARTRACE_DSH_API_KEY"), os.getenv("OPENAI_API_KEY"))))
    started = monotonic()
    try:
        with run_lock(destination):
            state, root_id = _execute_dsh(pdf, destination, config, expected["paper_sha256"],
                                          diagnosis["root_session_id"], committed=diagnosis["committed_round"],
                                          steps=steps, session_cwd=cwd)
        result = {"status": "completed", "judgment_status": state["status"], "paper": pdf.name,
                  "wall_seconds": monotonic() - started, "trace": checkpoint_trace(state, root_id, pdf.name),
                  "resumed_from_round": diagnosis["committed_round"]}
        result, warnings = _sanitize_audit_payload(result, pdf.parent, keys)
        result["serialization_warnings"] = warnings
    except Exception as exc:
        _write_new_json(destination / "result.json", {"status": "failed", "paper": pdf.name,
                                                      "error": _safe_error(str(exc), pdf.parent, keys)})
        _write_json(destination / "progress.json", _progress("failed"))
        _write_json(destination / "manifest.json", {**expected, "status": "failed"})
        raise ValueError("Recovery failed. Inspect result.json in the new output directory.") from exc
    _write_new_json(destination / "result.json", result)
    _write_json(destination / "progress.json", _progress("completed"))
    _write_json(destination / "manifest.json", {**expected, "status": "completed"})
    return {"status": state["status"], "root_session_id": root_id, "resumed_from_round": diagnosis["committed_round"]}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--resume-to", type=Path, metavar="NEW_OUTPUT")
    parser.add_argument("--paper", type=Path, help="Relocated copy of the original PDF")
    args = parser.parse_args(argv)
    try:
        print(json.dumps(recover(args.output, args.resume_to, args.paper), ensure_ascii=False, indent=2))
    except (OSError, KeyError, ValueError, StopIteration, TypeError, ModuleNotFoundError) as exc:
        parser.exit(1, f"DSH recovery: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
