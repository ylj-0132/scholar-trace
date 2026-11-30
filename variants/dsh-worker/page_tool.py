"""Single-tool MCP stdio server for one frozen Worker task."""

import json
import sys
from pathlib import Path

from deep_research.dsh.page_bridge import read_pages

TOOL = {
    "name": "read_pages",
    "description": "Read text and rendered images for the selected PDF pages.",
    "inputSchema": {
        "type": "object",
        "properties": {"pages": {"type": "array", "items": {"type": "integer"}, "minItems": 1}},
        "required": ["pages"],
        "additionalProperties": False,
    },
}


def serve(pdf, allowed):
    for line in sys.stdin.buffer:
        request = json.loads(line)
        if "id" not in request:
            continue
        response = {"jsonrpc": "2.0", "id": request["id"]}
        method = request.get("method")
        params = request.get("params", {})
        if method == "initialize":
            result = {"protocolVersion": params["protocolVersion"],
                      "capabilities": {"tools": {}},
                      "serverInfo": {"name": "scholartrace-pages", "version": "0.1.0"}}
        elif method == "ping":
            result = {}
        elif method == "tools/list":
            result = {"tools": [TOOL]}
        elif method == "tools/call" and params.get("name") == TOOL["name"]:
            try:
                result = {"content": read_pages(pdf, allowed, params.get("arguments", {}).get("pages"))}
            except ValueError as exc:
                result = {"isError": True, "content": [{"type": "text", "text": str(exc)}]}
            except (KeyError, OSError, RuntimeError):
                result = {"isError": True, "content": [{"type": "text", "text": "Page rendering failed"}]}
        else:
            response["error"] = {"code": -32601, "message": "Method not found"}
            result = None
        if result is not None:
            response["result"] = result
        print(json.dumps(response), flush=True)


if __name__ == "__main__":
    fixture = json.loads(Path(sys.argv[1]).read_text(encoding="utf8"))
    serve(Path(fixture["pdf"]), set(fixture["pages"]))
