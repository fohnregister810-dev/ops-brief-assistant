from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import urllib.error
import urllib.request
from io import StringIO
from pathlib import Path

from ops_brief_assistant.api_server import create_server
from ops_brief_assistant.assistant import AssistantService, validate_assistant_payload
from ops_brief_assistant.knowledge import KnowledgeRetriever, load_knowledge_base
from ops_brief_assistant.mcp_server import OpsBriefMCPServer

ROOT = Path(__file__).resolve().parents[1]


def _service() -> AssistantService:
    chunks = load_knowledge_base(ROOT / "knowledge_base")
    return AssistantService(KnowledgeRetriever(chunks))


def _http_request(
    url: str, payload: dict[str, object] | None = None
) -> tuple[int, dict[str, object]]:
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8") if payload is not None else None
    method = "POST" if payload is not None else "GET"
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read().decode("utf-8"))


def test_http_api_health_ask_diff_and_errors() -> None:
    server = create_server(_service(), host="127.0.0.1", port=0, mode="extractive")
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base = f"http://127.0.0.1:{port}"
        status, health = _http_request(f"{base}/health")
        assert status == 200
        assert health == {"status": "ok", "mode": "extractive", "knowledge_chunks": 11}

        status, ans = _http_request(f"{base}/ask", {"query": "Когда закрывается гостевой список?"})
        assert status == 200
        assert validate_assistant_payload(ans) == []
        assert ans["source_doc"] == "03_guest_lists.md"
        assert ans["escalate_to_human"] is False

        status, esc = _http_request(f"{base}/ask", {"query": "Что делать при травме на площадке?"})
        assert status == 200
        assert esc["escalate_to_human"] is True and esc["source_doc"] is None

        status, bad = _http_request(f"{base}/ask", {"query": "   "})
        assert status == 400 and "query" in str(bad["error"])

        prev = json.loads(
            (ROOT / "demo_data" / "schedule_previous.json").read_text(encoding="utf-8")
        )
        curr = json.loads(
            (ROOT / "demo_data" / "schedule_current.json").read_text(encoding="utf-8")
        )
        status, diff_resp = _http_request(
            f"{base}/diff", {"previous": prev, "current": curr, "as_of_date": "2026-12-14"}
        )
        assert status == 200
        assert diff_resp["changes"]["summary"]["total"] == 6
        assert "Сводка изменений расписания" in str(diff_resp["telegram_digest"])
        assert str(diff_resp["brief_markdown"]).startswith("# Операционный бриф изменений")

        status, _ = _http_request(f"{base}/unknown")
        assert status == 404
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_mcp_server_stdio_initialize_list_and_tool_calls() -> None:
    prev = json.loads((ROOT / "demo_data" / "schedule_previous.json").read_text(encoding="utf-8"))
    curr = json.loads((ROOT / "demo_data" / "schedule_current.json").read_text(encoding="utf-8"))
    requests = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "ask_knowledge_base",
                "arguments": {"query": "За сколько дней согласуется площадка?"},
            },
        },
        {
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {
                "name": "diff_schedule",
                "arguments": {"previous": prev, "current": curr},
            },
        },
        {"jsonrpc": "2.0", "id": 5, "method": "unknown/method"},
    ]
    stdin = StringIO("\n".join(json.dumps(req, ensure_ascii=False) for req in requests) + "\n")
    stdout = StringIO()

    code = OpsBriefMCPServer(_service()).serve_stdio(stdin=stdin, stdout=stdout)
    assert code == 0
    responses = [json.loads(line) for line in stdout.getvalue().splitlines() if line.strip()]
    assert len(responses) == 5  # notifications/initialized не даёт ответа

    assert responses[0]["result"]["serverInfo"]["name"] == "ops-brief-assistant"
    tool_names = [tool["name"] for tool in responses[1]["result"]["tools"]]
    assert tool_names == ["ask_knowledge_base", "diff_schedule"]

    ask_payload = json.loads(responses[2]["result"]["content"][0]["text"])
    assert validate_assistant_payload(ask_payload) == []
    assert ask_payload["source_doc"] == "02_venue_and_timing.md"

    diff_payload = json.loads(responses[3]["result"]["content"][0]["text"])
    assert diff_payload["changes"]["summary"]["urgent"] == 4
    assert responses[4]["error"]["code"] == -32601


def test_mcp_entrypoint_subprocess_smoke() -> None:
    env = dict(os.environ)
    env["PYTHONUTF8"] = "1"
    line = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "tools/list"}) + "\n"
    process = subprocess.run(
        [sys.executable, str(ROOT / "main.py"), "--mcp"],
        input=line,
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=30,
    )
    assert process.returncode == 0, process.stderr
    reply = json.loads(process.stdout.strip())
    assert [tool["name"] for tool in reply["result"]["tools"]] == [
        "ask_knowledge_base",
        "diff_schedule",
    ]
