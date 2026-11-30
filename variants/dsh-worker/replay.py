"""Replay LightMem's frozen Worker task through DSH with a loopback model."""

import base64
import hashlib
import json
import sys
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, HTTPServer
from importlib.metadata import version
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread

from PIL import Image, ImageChops, ImageStat

from deep_research.llm import parse_json_strict
from deep_research.paper_agent import EvidenceTask, FindingEvidence, ResearchContext
from deep_research.paper_agent_runtime import _parse_evidence_result
from page_tool import read_pages

ROOT = Path(__file__).resolve().parents[2]
TOOL_NAME = "mcp__paper__read_pages"


@contextmanager
def model_server(pages, reply):
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def do_POST(self):
            if self.path == "/v1/files":
                self.send_error(404)  # Exercise the adapter's inline-image fallback.
                return
            if self.path != "/v1/messages" or len(requests) >= 2:
                self.send_error(400)
                return
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append(body)
            if len(requests) == 1:
                block = {"type": "tool_use", "id": "call_read_pages", "name": TOOL_NAME, "input": {}}
                delta = {"type": "input_json_delta", "partial_json": json.dumps({"pages": pages})}
                reason = "tool_use"
            else:
                block = {"type": "text", "text": ""}
                delta, reason = {"type": "text_delta", "text": reply}, "end_turn"
            events = [
                {"type": "message_start", "message": {"id": "local-fixture", "model": body["model"],
                 "type": "message", "role": "assistant", "content": [], "usage": {"input_tokens": 1}}},
                {"type": "content_block_start", "index": 0, "content_block": block},
                {"type": "content_block_delta", "index": 0, "delta": delta},
                {"type": "content_block_stop", "index": 0},
                {"type": "message_delta", "delta": {"stop_reason": reason}, "usage": {"output_tokens": 1}},
                {"type": "message_stop"},
            ]
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for event in events:
                self.wfile.write(f"event: {event['type']}\ndata: {json.dumps(event)}\n\n".encode())

    with HTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}/v1", requests
        finally:
            server.shutdown()
            thread.join()


def load_task():
    audit = ROOT / "data/audits/lightmem-20260922-reading-01"
    pdf = ROOT / "paper/memory/lightweight.pdf"
    manifest = json.loads((audit / "manifest.json").read_text(encoding="utf8"))
    assert hashlib.sha256(pdf.read_bytes()).hexdigest() == manifest["paper_sha256"]
    trace = json.loads((audit / "result.json").read_text(encoding="utf8"))["trace"]
    worker = trace["steps"][1]["results"][1]
    call = next(c for c in trace["model_calls"] if c["call_id"] == "call-011")
    prompt = json.loads(call["user_prompt"])
    pages = {p["page_number"]: p["text"] for p in prompt.pop("selected_pages")}
    assert list(pages) == worker["pages_read"] == [p["page_number"] for p in call["image_inputs"]]
    return pdf, worker, call, prompt, pages


def run_case(home, pdf, pages, system, prompt, requested, reply):
    from deepseek_harness import DeepSeekHarness

    home.mkdir()
    fixture = home / "pages.json"
    fixture.write_text(json.dumps({"pdf": str(pdf), "pages": list(pages)}), encoding="utf8")
    disabled = ("tool-fs", "tool-working-directory", "persistent-pwsh", "persistent-bash",
                "compaction-basic", "image-offload", "session-log-deepseek",
                "deepseek-llm-api-extensions", "llm-retry", "mcp-resources")
    patch = [{"id": name, "disabled": True} for name in disabled]
    patch.append({"insert": [{"id": "paper-mcp", "name": "@deepseek-ai/dsh-mcp-client",
                              "config": {"transport": "stdio", "serverName": "paper",
                                         "command": sys.executable,
                                         "args": ["-B", str(Path(__file__).with_name("page_tool.py")), str(fixture)],
                                         "cwd": str(home), "env": {"PYTHONPATH": str(ROOT / "src")},
                                         "failOnStartupError": True}}]})
    overlay = home / "worker.yml"
    overlay.write_text(json.dumps(patch), encoding="utf8")
    with model_server(requested, reply) as (url, requests):
        with DeepSeekHarness(
            dsh_home=str(home), cwd=str(home), profile="sdk-minimal",
            provider="deepseek-official", model="deepseek-flash",
            base_url=url, api_key="local-fixture", patches=(str(overlay),),
            env={"DSH_SYSTEM_PROMPT": system, "NO_PROXY": "127.0.0.1,localhost"},
        ) as harness:
            result = harness.run(json.dumps(prompt, ensure_ascii=False), session_id=home.name)
    assert result.session_id == home.name
    if result.finish_reason != "completed":
        terminal = [e for e in result.events if e.get("type") == "turn/end"]
        raise RuntimeError(f"DSH ended with {result.finish_reason} after {len(requests)} requests: {terminal}")
    assert len(requests) == 2, f"expected two model requests, got {len(requests)}"
    tool_names = [t["name"] for t in requests[0]["tools"]]
    assert tool_names == [TOOL_NAME], tool_names
    assert [t["name"] for t in requests[1]["tools"]] == [TOOL_NAME]
    event_types = [e["type"] for e in result.events]
    for event in ("tool/call", "tool/result", "turn/end"):
        assert event in event_types, event_types
    logs = list((home / "sessions").rglob("*.jsonl"))
    assert any('"tool/result"' in path.read_text(encoding="utf8") for path in logs)
    return result, requests


def verify_images(message, expected):
    tools = [block for turn in message["messages"] for block in turn["content"]
             if block["type"] == "tool_result"]
    assert len(tools) == 1
    contents = tools[0]["content"]
    sent = [b["source"]["data"] for b in contents
            if b["type"] == "image" and b["source"]["type"] == "base64"]
    original = [b["data"] for b in expected if b["type"] == "image"]
    diagnostics = [line for b in contents if b["type"] == "text"
                   for line in b["text"].splitlines() if "[image unavailable:" in line]
    assert len(sent) == len(original), (len(sent), len(original), sorted(set(diagnostics)))

    def preview(data):
        with Image.open(BytesIO(base64.b64decode(data, validate=True))) as image:
            return image.convert("L").resize((128, 128), Image.Resampling.LANCZOS)

    # The attachment adapter may resize or re-encode an image. Match rendered
    # content in page order, also ruling out accidental substitution of another page.
    previews = [preview(data) for data in original]
    for i, data in enumerate(sent):
        actual = preview(data)
        differences = [ImageStat.Stat(ImageChops.difference(actual, ref)).mean[0] for ref in previews]
        assert differences[i] < 3 and differences.index(min(differences)) == i, (i, differences)
    return sum(a == b for a, b in zip(sent, original)), len(sent)


def main():
    assert version("deepseek-harness-sdk") == "0.2.2rc2"
    pdf, worker, call, prompt, pages = load_task()
    expected = read_pages(pdf, pages, list(pages))
    prompt["page_tool_instruction"] = "Call read_pages once with all listed page numbers before answering."
    with TemporaryDirectory(prefix="scholartrace-dsh-worker-") as tmp:
        home = Path(tmp)
        result, requests = run_case(home / "lightmem-r2-t2", pdf, pages, call["system_prompt"],
                                    prompt, list(pages), json.dumps(call["parsed_response"]))
        wire = json.dumps(requests[1]["messages"], ensure_ascii=False)
        for block in expected:
            if block["type"] == "text":
                assert json.dumps(block["text"], ensure_ascii=False)[1:-1] in wire
        exact_images, image_count = verify_images(requests[1], expected)

        task = EvidenceTask(**{**worker["task"], "rubric_ids": tuple(worker["task"]["rubric_ids"]),
                              "related_finding_ids": tuple(worker["task"]["related_finding_ids"])})
        context = tuple(ResearchContext(**{**entry,
                        "evidence_items": tuple(FindingEvidence(**item) for item in entry["evidence_items"]),
                        "task_rubric_ids": tuple(entry["task_rubric_ids"]),
                        "prior_finding_ids": tuple(entry["prior_finding_ids"])})
                        for entry in worker["research_context"])
        parsed = _parse_evidence_result(
            task=task, payload=parse_json_strict(result.final_response), selected_pages=tuple(pages),
            selected_text=pages, location_rationale=worker["location_rationale"], research_context=context,
        )
        assert not parsed.error, parsed.error
        assert len(parsed.structured_findings) == len(worker["structured_findings"])
        assert parsed.structured_findings[4].finding == worker["structured_findings"][4]["finding"]
        bad, bad_requests = run_case(home / "lightmem-rejected", pdf, pages, call["system_prompt"],
                                     prompt, [1], "not JSON")
        assert "allowed pages" in json.dumps(bad_requests[1]["messages"])
        try:
            parse_json_strict(bad.final_response)
        except ValueError:
            pass
        else:
            raise AssertionError("Invalid JSON accepted")
        print(f"{result.session_id} / call-011 / r2-t2-f5: {len(pages)} pages, "
              f"{image_count} matching page images ({exact_images} byte-identical), two model requests; "
              "persisted tool events, scope rejection and invalid JSON checked")


if __name__ == "__main__":
    main()
