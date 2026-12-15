"""Встроенный HTTP API (stdlib) для n8n/workflow.json и внешних интеграций.

Эндпоинты:
- GET  /health -> статус сервиса, число разделов базы и режим работы
- POST /ask    -> {"query": "..."} -> строгий 5-польный JSON ассистента
- POST /diff   -> {"previous": {...}, "current": {...}, "as_of_date"?: "..."} -> дифф и бриф
"""

from __future__ import annotations

import json
from datetime import date
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from .assistant import AssistantService
from .brief import format_telegram_digest, render_brief_markdown, schedule_changes_payload
from .schedule import ScheduleError, ScheduleSnapshot, diff_snapshots, parse_event


def _parse_snapshot_dict(raw: object, label: str) -> ScheduleSnapshot:
    if not isinstance(raw, dict):
        raise ScheduleError(f"Поле {label} должно быть JSON-объектом")
    raw_date = raw.get("snapshot_date")
    raw_events = raw.get("events")
    if not isinstance(raw_date, str) or not isinstance(raw_events, list):
        raise ScheduleError(f"Поле {label} должно содержать snapshot_date и список events")
    try:
        snapshot_date = date.fromisoformat(raw_date)
    except ValueError as exc:
        raise ScheduleError(f"{label}.snapshot_date должен быть в формате ГГГГ-ММ-ДД") from exc
    events = []
    for idx, item in enumerate(raw_events, start=1):
        if not isinstance(item, dict):
            raise ScheduleError(f"{label}.events[{idx}] должен быть объектом")
        events.append(parse_event(item))
    return ScheduleSnapshot(snapshot_date=snapshot_date, events=tuple(events))


class OpsBriefHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True

    def __init__(
        self,
        server_address: tuple[str, int],
        service: AssistantService,
        *,
        mode: str = "extractive",
    ) -> None:
        self.assistant_service = service
        self.mode = mode
        super().__init__(server_address, OpsBriefRequestHandler)


class OpsBriefRequestHandler(BaseHTTPRequestHandler):
    server: OpsBriefHTTPServer

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        return  # не засоряем stdout/stderr в тестах и сервисе

    def _send_json(self, status: HTTPStatus, payload: dict[str, Any]) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(int(status))
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_json_body(self) -> dict[str, Any]:
        length_header = self.headers.get("Content-Length")
        if not length_header:
            raise ValueError("Пустое тело запроса")
        try:
            length = int(length_header)
        except ValueError as exc:
            raise ValueError("Некорректный заголовок Content-Length") from exc
        if length < 0 or length > 2_000_000:
            raise ValueError("Слишком большой размер тела запроса")
        raw = self.rfile.read(length).decode("utf-8")
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Некорректный JSON: {exc.msg}") from exc
        if not isinstance(parsed, dict):
            raise ValueError("Тело запроса должно быть JSON-объектом")
        return parsed

    def do_GET(self) -> None:  # noqa: N802
        path = self.path.split("?", maxsplit=1)[0]
        if path == "/health":
            self._send_json(
                HTTPStatus.OK,
                {
                    "status": "ok",
                    "mode": self.server.mode,
                    "knowledge_chunks": len(self.server.assistant_service.retriever.chunks),
                },
            )
            return
        self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Неизвестный путь: {path}"})

    def do_POST(self) -> None:  # noqa: N802
        path = self.path.split("?", maxsplit=1)[0]
        if path == "/ask":
            try:
                body = self._read_json_body()
            except ValueError as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                return
            query = body.get("query")
            if not isinstance(query, str) or not query.strip():
                self._send_json(
                    HTTPStatus.BAD_REQUEST,
                    {"error": "Поле query обязательно и должно быть строкой"},
                )
                return
            answer = self.server.assistant_service.answer(query)
            self._send_json(HTTPStatus.OK, answer.to_dict())
            return

        if path == "/diff":
            try:
                body = self._read_json_body()
                previous = _parse_snapshot_dict(body.get("previous"), "previous")
                current = _parse_snapshot_dict(body.get("current"), "current")
                raw_as_of = body.get("as_of_date")
                as_of = date.fromisoformat(str(raw_as_of)) if raw_as_of else current.snapshot_date
                delta = diff_snapshots(previous, current, as_of_date=as_of)
            except (ValueError, ScheduleError) as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                return
            self._send_json(
                HTTPStatus.OK,
                {
                    "changes": schedule_changes_payload(delta),
                    "telegram_digest": format_telegram_digest(delta),
                    "brief_markdown": render_brief_markdown(delta),
                },
            )
            return

        self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Неизвестный путь: {path}"})


def create_server(
    service: AssistantService,
    *,
    host: str = "127.0.0.1",
    port: int = 8000,
    mode: str = "extractive",
) -> OpsBriefHTTPServer:
    """Создать HTTP-сервер, совместимый с узлом httpRequest в n8n/workflow.json."""
    return OpsBriefHTTPServer((host, port), service, mode=mode)
