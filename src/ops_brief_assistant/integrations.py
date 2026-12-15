"""Адаптеры live-интеграций: Telegram Bot API и Google Sheets (чтение расписания и журнал)."""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Sequence
from datetime import date
from pathlib import Path
from typing import Protocol

from .assistant import AssistantAnswer
from .schedule import (
    XLSX_HEADERS,
    ScheduleError,
    ScheduleEvent,
    ScheduleSnapshot,
    parse_event,
)

HttpTransport = Callable[[str, dict[str, str], dict[str, object], float], tuple[int, str]]


class IntegrationError(RuntimeError):
    """Ошибка внешней интеграции Telegram или Google Sheets."""


def _default_transport(
    url: str, headers: dict[str, str], payload: dict[str, object], timeout: float
) -> tuple[int, str]:
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    request = urllib.request.Request(url, data=data, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status, response.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace") if exc.fp is not None else ""
        return exc.code, body
    except urllib.error.URLError as exc:
        raise IntegrationError(f"Сетевой сбой: {exc.reason}") from exc


class TelegramBotNotifier:
    """Отправляет plain-text сводку через Telegram Bot API с повтором временных сбоев."""

    def __init__(
        self,
        bot_token: str,
        chat_id: str,
        *,
        api_base: str = "https://api.telegram.org",
        timeout: float = 15.0,
        max_attempts: int = 3,
        transport: HttpTransport = _default_transport,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if not bot_token.strip() or not chat_id.strip():
            raise ValueError("bot_token и chat_id не должны быть пустыми")
        self._token = bot_token.strip()
        self._chat_id = chat_id.strip()
        self._api_base = api_base.rstrip("/")
        self._timeout = timeout
        self._max_attempts = max_attempts
        self._transport = transport
        self._sleep = sleep

    def send(self, message: str) -> None:
        if not message.strip():
            raise ValueError("Нельзя отправить пустое сообщение в Telegram")
        url = f"{self._api_base}/bot{self._token}/sendMessage"
        headers = {"Content-Type": "application/json"}
        payload: dict[str, object] = {
            "chat_id": self._chat_id,
            "text": message,
            "disable_web_page_preview": True,
        }
        last_error: str | None = None
        for attempt in range(1, self._max_attempts + 1):
            status, body = self._transport(url, headers, payload, self._timeout)
            if status == 429 or status >= 500:
                last_error = f"Telegram: временный ответ HTTP {status}"
                if attempt < self._max_attempts:
                    self._sleep(0.5 * attempt)
                    continue
                raise IntegrationError(last_error)
            if status >= 400:
                raise IntegrationError(f"Telegram: постоянная ошибка HTTP {status}")
            try:
                parsed = json.loads(body)
            except ValueError as exc:
                raise IntegrationError("Telegram: некорректный JSON в ответе") from exc
            if not isinstance(parsed, dict) or parsed.get("ok") is not True:
                raise IntegrationError("Telegram отклонил сообщение")
            return
        raise IntegrationError(last_error or "Telegram: не удалось отправить сообщение")


class WorksheetLike(Protocol):
    def get_all_values(self) -> list[list[str]]: ...

    def append_row(self, values: Sequence[object]) -> object: ...


class SpreadsheetLike(Protocol):
    def worksheet(self, title: str) -> WorksheetLike: ...


class GoogleSheetsScheduleAdapter:
    """Читает расписание из листа Google Sheets и дописывает журнал ответов ассистента."""

    def __init__(
        self,
        *,
        spreadsheet: SpreadsheetLike | None = None,
        spreadsheet_id: str | None = None,
        service_account_file: Path | None = None,
    ) -> None:
        if spreadsheet is None and (not spreadsheet_id or service_account_file is None):
            raise ValueError(
                "Передайте spreadsheet либо пару spreadsheet_id и service_account_file"
            )
        self._spreadsheet = spreadsheet
        self._spreadsheet_id = spreadsheet_id
        self._service_account_file = service_account_file

    def _open(self) -> SpreadsheetLike:
        if self._spreadsheet is not None:
            return self._spreadsheet
        try:
            import gspread  # type: ignore[import-not-found]
        except ImportError as exc:
            raise IntegrationError(
                "Для Google Sheets установите опциональную группу: pip install -e '.[sheets]'"
            ) from exc
        assert self._service_account_file is not None and self._spreadsheet_id is not None
        client = gspread.service_account(filename=str(self._service_account_file))
        return client.open_by_key(self._spreadsheet_id)

    def read_schedule(self, sheet_name: str, snapshot_date: date) -> ScheduleSnapshot:
        worksheet = self._open().worksheet(sheet_name)
        rows = worksheet.get_all_values()
        if not rows:
            raise ScheduleError(f"Лист Google Sheets «{sheet_name}» пуст")
        headers = [cell.strip() for cell in rows[0]]
        indexes: dict[str, int] = {}
        for idx, header in enumerate(headers):
            if header in XLSX_HEADERS:
                indexes[XLSX_HEADERS[header]] = idx
        missing = [header for header, field in XLSX_HEADERS.items() if field not in indexes]
        if missing:
            raise ScheduleError("В Google Sheets не хватает колонок: " + ", ".join(missing))

        events: list[ScheduleEvent] = []
        for row_number, row in enumerate(rows[1:], start=2):
            if all(not cell.strip() for cell in row):
                continue
            raw_event = {
                field: (row[col].strip() if col < len(row) else "")
                for field, col in indexes.items()
            }
            try:
                events.append(parse_event(raw_event))
            except ScheduleError as exc:
                raise ScheduleError(f"Строка {row_number}: {exc}") from exc
        return ScheduleSnapshot(snapshot_date=snapshot_date, events=tuple(events))

    def append_assistant_log(
        self,
        sheet_name: str,
        *,
        timestamp_iso: str,
        query: str,
        answer: AssistantAnswer,
    ) -> None:
        worksheet = self._open().worksheet(sheet_name)
        worksheet.append_row(
            [
                timestamp_iso,
                query,
                answer.escalate_to_human,
                answer.confidence,
                answer.source_doc or "",
                answer.reason,
            ]
        )
