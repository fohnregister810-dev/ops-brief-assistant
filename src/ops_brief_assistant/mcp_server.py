"""Автономный MCP-сервер (Model Context Protocol, JSON-RPC 2.0 over stdio).

Предоставляет ИИ-агентам два инструмента поверх ядра проекта:
- ask_knowledge_base: поиск ответа в регламентах с возвратом строгого JSON и эскалацией;
- diff_schedule: сравнение двух снимков расписания и сборка Telegram-сводки / Markdown-брифа.
"""

from __future__ import annotations

import json
import sys
from datetime import date
from typing import Any, TextIO

from .api_server import _parse_snapshot_dict
from .assistant import AssistantService
from .brief import format_telegram_digest, render_brief_markdown, schedule_changes_payload
from .schedule import ScheduleError, diff_snapshots

MCP_PROTOCOL_VERSION = "2024-11-05"

TOOL_DEFINITIONS: list[dict[str, Any]] = [
    {
        "name": "ask_knowledge_base",
        "description": (
            "Найти ответ в локальной базе операционных регламентов. Возвращает строгий JSON "
            "(answer, source_doc, confidence, escalate_to_human, reason)."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Вопрос сотрудника по регламентам"}
            },
            "required": ["query"],
        },
    },
    {
        "name": "diff_schedule",
        "description": (
            "Сравнить два снимка расписания мероприятий, выделить срочные изменения "
            "и собрать сводку для Telegram и Markdown-бриф."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "previous": {"type": "object", "description": "Предыдущий снимок расписания"},
                "current": {"type": "object", "description": "Текущий снимок расписания"},
                "as_of_date": {
                    "type": "string",
                    "description": "Опциональная дата среза ГГГГ-ММ-ДД",
                },
            },
            "required": ["previous", "current"],
        },
    },
]


class OpsBriefMCPServer:
    """Обработчик JSON-RPC 2.0 сообщений MCP без внешних библиотек."""

    def __init__(self, service: AssistantService) -> None:
        self.service = service

    def handle_request(self, request: dict[str, Any]) -> dict[str, Any] | None:
        method = request.get("method")
        req_id = request.get("id")
        params = request.get("params") or {}

        if method == "notifications/initialized":
            return None

        if method == "initialize":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": MCP_PROTOCOL_VERSION,
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "ops-brief-assistant", "version": "0.2.0"},
                },
            }

        if method == "ping":
            return {"jsonrpc": "2.0", "id": req_id, "result": {}}

        if method == "tools/list":
            return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOL_DEFINITIONS}}

        if method == "tools/call":
            if not isinstance(params, dict):
                return self._error(req_id, -32602, "params должен быть объектом")
            name = params.get("name")
            arguments = params.get("arguments") or {}
            if not isinstance(arguments, dict):
                return self._error(req_id, -32602, "arguments должен быть объектом")
            return self._call_tool(req_id, str(name or ""), arguments)

        return self._error(req_id, -32601, f"Неизвестный метод MCP: {method}")

    def _call_tool(self, req_id: Any, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        if name == "ask_knowledge_base":
            query = arguments.get("query")
            if not isinstance(query, str):
                return self._error(req_id, -32602, "Параметр query должен быть строкой")
            payload = self.service.answer(query).to_dict()
            return self._tool_result(req_id, payload)

        if name == "diff_schedule":
            try:
                previous = _parse_snapshot_dict(arguments.get("previous"), "previous")
                current = _parse_snapshot_dict(arguments.get("current"), "current")
                raw_as_of = arguments.get("as_of_date")
                as_of = date.fromisoformat(str(raw_as_of)) if raw_as_of else current.snapshot_date
                delta = diff_snapshots(previous, current, as_of_date=as_of)
            except (ValueError, ScheduleError) as exc:
                return self._tool_result(req_id, {"error": str(exc)}, is_error=True)
            payload = {
                "changes": schedule_changes_payload(delta),
                "telegram_digest": format_telegram_digest(delta),
                "brief_markdown": render_brief_markdown(delta),
            }
            return self._tool_result(req_id, payload)

        return self._error(req_id, -32602, f"Неизвестный инструмент: {name}")

    @staticmethod
    def _tool_result(
        req_id: Any, payload: dict[str, Any], *, is_error: bool = False
    ) -> dict[str, Any]:
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "content": [
                    {"type": "text", "text": json.dumps(payload, ensure_ascii=False, indent=2)}
                ],
                "isError": is_error,
            },
        }

    @staticmethod
    def _error(req_id: Any, code: int, message: str) -> dict[str, Any]:
        return {"jsonrpc": "2.0", "id": req_id, "error": {"code": code, "message": message}}

    def serve_stdio(
        self,
        *,
        stdin: TextIO | None = None,
        stdout: TextIO | None = None,
    ) -> int:
        reader = stdin if stdin is not None else sys.stdin
        writer = stdout if stdout is not None else sys.stdout
        for raw_line in reader:
            line = raw_line.strip()
            if not line:
                continue
            try:
                request = json.loads(line)
            except json.JSONDecodeError:
                response = self._error(None, -32700, "Parse error: некорректный JSON")
            else:
                if not isinstance(request, dict):
                    response = self._error(None, -32600, "Invalid Request")
                else:
                    response = self.handle_request(request)
            if response is not None:
                writer.write(json.dumps(response, ensure_ascii=False) + "\n")
                writer.flush()
        return 0
