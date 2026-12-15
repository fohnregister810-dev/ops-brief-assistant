"""Модель расписания, чтение снимков и детерминированный дифф."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from enum import StrEnum
from pathlib import Path
from typing import Any

from openpyxl import load_workbook


class ScheduleError(ValueError):
    """Ошибка структуры или значения в снимке расписания."""


class EventStatus(StrEnum):
    PLANNED = "ЗАПЛАНИРОВАНО"
    IN_PROGRESS = "В РАБОТЕ"
    APPROVED = "СОГЛАСОВАНО"
    CANCELLED = "ОТМЕНЕНО"
    COMPLETED = "ЗАВЕРШЕНО"


def _is_plain_date(value: object) -> bool:
    return isinstance(value, date) and not isinstance(value, datetime)


def _is_plain_time(value: object) -> bool:
    return isinstance(value, time) and value.tzinfo is None


@dataclass(frozen=True, slots=True)
class ScheduleEvent:
    event_id: str
    title: str
    event_date: date
    start_time: time
    venue: str
    owner: str
    status: EventStatus

    def __post_init__(self) -> None:
        if not isinstance(self.event_id, str) or not self.event_id.strip():
            raise ScheduleError("ID мероприятия должен быть непустой строкой")
        event_id = self.event_id.strip().upper()
        if any(ch.isspace() for ch in event_id):
            raise ScheduleError("ID мероприятия не должен содержать пробелы")
        object.__setattr__(self, "event_id", event_id)
        for field_name, label in (
            ("title", "название"),
            ("venue", "площадка"),
            ("owner", "ответственный"),
        ):
            value = getattr(self, field_name)
            if not isinstance(value, str) or not value.strip():
                raise ScheduleError(f"{event_id}: поле «{label}» не должно быть пустым")
            object.__setattr__(self, field_name, value.strip())
        if not _is_plain_date(self.event_date):
            raise ScheduleError(f"{event_id}: дата должна быть объектом date")
        if not _is_plain_time(self.start_time):
            raise ScheduleError(
                f"{event_id}: время начала должно быть объектом time без часового пояса"
            )
        if not isinstance(self.status, EventStatus):
            raise ScheduleError(f"{event_id}: статус должен быть EventStatus")

    def to_dict(self) -> dict[str, str]:
        return {
            "event_id": self.event_id,
            "title": self.title,
            "event_date": self.event_date.isoformat(),
            "start_time": self.start_time.strftime("%H:%M"),
            "venue": self.venue,
            "owner": self.owner,
            "status": self.status.value,
        }


@dataclass(frozen=True, slots=True)
class ScheduleSnapshot:
    snapshot_date: date
    events: tuple[ScheduleEvent, ...]

    def __post_init__(self) -> None:
        if not _is_plain_date(self.snapshot_date):
            raise ScheduleError("Дата снимка должна быть объектом date")
        if not isinstance(self.events, tuple):
            raise ScheduleError("События снимка должны быть tuple")
        seen: set[str] = set()
        for event in self.events:
            if not isinstance(event, ScheduleEvent):
                raise ScheduleError("Снимок должен содержать только ScheduleEvent")
            if event.event_id in seen:
                raise ScheduleError(f"Повторяющийся ID мероприятия: {event.event_id}")
            seen.add(event.event_id)

    def by_id(self) -> dict[str, ScheduleEvent]:
        return {event.event_id: event for event in self.events}


def parse_event(row: Mapping[str, Any]) -> ScheduleEvent:
    """Собрать событие из JSON-совместимого словаря и понятно объяснить ошибку."""
    required = ("event_id", "title", "event_date", "start_time", "venue", "owner", "status")
    missing = [name for name in required if name not in row or row[name] in (None, "")]
    if missing:
        raise ScheduleError(f"В мероприятии не хватает полей: {', '.join(missing)}")
    raw_date = row["event_date"]
    raw_time = row["start_time"]
    event_id = str(row["event_id"])
    try:
        event_date = date.fromisoformat(str(raw_date))
    except ValueError as exc:
        raise ScheduleError(f"{event_id}: дата должна быть в формате ГГГГ-ММ-ДД") from exc
    try:
        start_time = time.fromisoformat(str(raw_time))
    except ValueError as exc:
        raise ScheduleError(f"{event_id}: время должно быть в формате ЧЧ:ММ") from exc
    raw_status = str(row["status"]).strip().upper()
    try:
        status = EventStatus(raw_status)
    except ValueError as exc:
        allowed = ", ".join(item.value for item in EventStatus)
        raise ScheduleError(
            f"{event_id}: неизвестный статус «{row['status']}». Допустимо: {allowed}"
        ) from exc
    if start_time.tzinfo is not None:
        raise ScheduleError(f"{event_id}: время не должно содержать часовой пояс")
    return ScheduleEvent(
        event_id=event_id,
        title=str(row["title"]),
        event_date=event_date,
        start_time=start_time,
        venue=str(row["venue"]),
        owner=str(row["owner"]),
        status=status,
    )


def load_snapshot_json(path: Path) -> ScheduleSnapshot:
    """Прочитать снимок вида {"snapshot_date": "ГГГГ-ММ-ДД", "events": [...]}."""
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ScheduleError(f"Некорректный JSON снимка {path}: {exc.msg}") from exc
    if not isinstance(payload, dict):
        raise ScheduleError("Корень снимка должен быть JSON-объектом")
    if "snapshot_date" not in payload or not isinstance(payload.get("events"), list):
        raise ScheduleError("Снимок должен содержать snapshot_date и список events")
    try:
        snapshot_date = date.fromisoformat(str(payload["snapshot_date"]))
    except ValueError as exc:
        raise ScheduleError("snapshot_date должен быть в формате ГГГГ-ММ-ДД") from exc
    events: list[ScheduleEvent] = []
    for index, raw_event in enumerate(payload["events"], start=1):
        if not isinstance(raw_event, dict):
            raise ScheduleError(f"Событие #{index} должно быть объектом")
        events.append(parse_event(raw_event))
    return ScheduleSnapshot(snapshot_date=snapshot_date, events=tuple(events))


XLSX_HEADERS: dict[str, str] = {
    "ID": "event_id",
    "Мероприятие": "title",
    "Дата": "event_date",
    "Начало": "start_time",
    "Площадка": "venue",
    "Ответственный": "owner",
    "Статус": "status",
}


def _xlsx_date(value: object, row_number: int) -> date:
    if isinstance(value, datetime):
        return value.date()
    if _is_plain_date(value):
        return value  # type: ignore[return-value]
    if isinstance(value, str) and value.strip():
        try:
            return date.fromisoformat(value.strip())
        except ValueError as exc:
            raise ScheduleError(f"Строка {row_number}: дата не распознана") from exc
    raise ScheduleError(f"Строка {row_number}: поле «Дата» пустое или неверного типа")


def _xlsx_time(value: object, row_number: int) -> time:
    if isinstance(value, datetime):
        return value.time()
    if _is_plain_time(value):
        return value  # type: ignore[return-value]
    if isinstance(value, str) and value.strip():
        try:
            parsed = time.fromisoformat(value.strip())
        except ValueError as exc:
            raise ScheduleError(f"Строка {row_number}: время не распознано") from exc
        if parsed.tzinfo is not None:
            raise ScheduleError(f"Строка {row_number}: время не должно содержать часовой пояс")
        return parsed.replace(microsecond=0)
    if isinstance(value, (int, float)) and not isinstance(value, bool) and 0 <= value < 1:
        total_seconds = round(value * 24 * 60 * 60)
        hours, remainder = divmod(total_seconds, 3600)
        minutes, seconds = divmod(remainder, 60)
        return time(hours % 24, minutes, seconds)
    raise ScheduleError(f"Строка {row_number}: поле «Начало» пустое или неверного типа")


def _row_cell(row: tuple[object, ...], indexes: dict[str, int], field: str) -> object:
    column = indexes[field]
    return row[column] if column < len(row) else None


def read_schedule_xlsx(path: Path) -> tuple[ScheduleEvent, ...]:
    """Прочитать активный лист Excel с обязательными русскими колонками из XLSX_HEADERS."""
    workbook = load_workbook(Path(path), read_only=True, data_only=True)
    try:
        sheet = workbook.active
        rows = sheet.iter_rows(values_only=True)
        raw_headers = next(rows, None)
        if raw_headers is None:
            raise ScheduleError("Лист Excel пуст")
        headers = [str(value).strip() if value is not None else "" for value in raw_headers]
        indexes: dict[str, int] = {}
        for column, header in enumerate(headers):
            if header in XLSX_HEADERS:
                indexes[XLSX_HEADERS[header]] = column
        missing = [header for header, field in XLSX_HEADERS.items() if field not in indexes]
        if missing:
            raise ScheduleError(f"В Excel не хватает колонок: {', '.join(missing)}")
        events: list[ScheduleEvent] = []
        seen_ids: set[str] = set()
        for row_number, row in enumerate(rows, start=2):
            if all(value is None or str(value).strip() == "" for value in row):
                continue

            raw_status = _row_cell(row, indexes, "status")
            if raw_status is None or not str(raw_status).strip():
                raise ScheduleError(f"Строка {row_number}: пустой статус")
            raw_event = {
                "event_id": _row_cell(row, indexes, "event_id"),
                "title": _row_cell(row, indexes, "title"),
                "event_date": _xlsx_date(_row_cell(row, indexes, "event_date"), row_number),
                "start_time": _xlsx_time(_row_cell(row, indexes, "start_time"), row_number),
                "venue": _row_cell(row, indexes, "venue"),
                "owner": _row_cell(row, indexes, "owner"),
                "status": raw_status,
            }
            try:
                event = parse_event(raw_event)
            except ScheduleError as exc:
                raise ScheduleError(f"Строка {row_number}: {exc}") from exc
            if event.event_id in seen_ids:
                raise ScheduleError(f"Повторяющийся ID мероприятия: {event.event_id}")
            seen_ids.add(event.event_id)
            events.append(event)
        return tuple(events)
    finally:
        workbook.close()


TRACKED_FIELDS: tuple[tuple[str, str], ...] = (
    ("title", "Название"),
    ("event_date", "Дата"),
    ("start_time", "Начало"),
    ("venue", "Площадка"),
    ("owner", "Ответственный"),
    ("status", "Статус"),
)


class ChangeKind(StrEnum):
    ADDED = "ДОБАВЛЕНО"
    REMOVED = "УДАЛЕНО"
    CHANGED = "ИЗМЕНЕНО"


class Urgency(StrEnum):
    HIGH = "СРОЧНО"
    NORMAL = "ПЛАНОВО"


@dataclass(frozen=True, slots=True)
class FieldChange:
    field: str
    label: str
    before: str
    after: str


@dataclass(frozen=True, slots=True)
class EventDelta:
    event_id: str
    kind: ChangeKind
    before: ScheduleEvent | None
    after: ScheduleEvent | None
    changes: tuple[FieldChange, ...]
    urgency: Urgency
    urgency_reason: str

    @property
    def title(self) -> str:
        event = self.after if self.after is not None else self.before
        if event is None:  # pragma: no cover - защищено конструктором диффа
            raise ScheduleError(f"{self.event_id}: отсутствуют оба состояния")
        return event.title


@dataclass(frozen=True, slots=True)
class ScheduleDelta:
    as_of_date: date
    previous_snapshot_date: date
    current_snapshot_date: date
    items: tuple[EventDelta, ...]

    def count(self, kind: ChangeKind) -> int:
        return sum(1 for item in self.items if item.kind is kind)

    @property
    def total(self) -> int:
        return len(self.items)

    @property
    def added(self) -> int:
        return self.count(ChangeKind.ADDED)

    @property
    def removed(self) -> int:
        return self.count(ChangeKind.REMOVED)

    @property
    def modified(self) -> int:
        return self.count(ChangeKind.CHANGED)

    @property
    def urgent(self) -> int:
        return sum(1 for item in self.items if item.urgency is Urgency.HIGH)

    @property
    def normal(self) -> int:
        return sum(1 for item in self.items if item.urgency is Urgency.NORMAL)


def format_field_value(field: str, value: object) -> str:
    if isinstance(value, datetime):
        return value.strftime("%d.%m.%Y %H:%M")
    if isinstance(value, date):
        return value.strftime("%d.%m.%Y")
    if isinstance(value, time):
        return value.strftime("%H:%M")
    if isinstance(value, EventStatus):
        return value.value
    return str(value)


def _assess_urgency(
    kind: ChangeKind,
    before: ScheduleEvent | None,
    after: ScheduleEvent | None,
    as_of_date: date,
) -> tuple[Urgency, str]:
    window_end = as_of_date + timedelta(days=3)
    if kind is ChangeKind.REMOVED:
        return (
            Urgency.HIGH,
            "Мероприятие исчезло из нового снимка: проверьте отмену и предупредите площадку.",
        )
    if (
        after is not None
        and after.status is EventStatus.CANCELLED
        and (before is None or before.status is not EventStatus.CANCELLED)
    ):
        return Urgency.HIGH, "Статус изменён на ОТМЕНЕНО."
    if after is not None and after.event_date <= window_end:
        reason = (
            f"Изменение затрагивает мероприятие не позднее {window_end:%d.%m.%Y} "
            "(трёхдневное окно)."
        )
        return Urgency.HIGH, reason
    return Urgency.NORMAL, "Мероприятие позже трёхдневного окна: плановое обновление."


def diff_snapshots(
    previous: ScheduleSnapshot, current: ScheduleSnapshot, as_of_date: date | None = None
) -> ScheduleDelta:
    """Сравнить снимки по ID; изменения только в служебных полях не создают шума."""
    as_of = as_of_date or current.snapshot_date
    if not _is_plain_date(as_of):
        raise ScheduleError("as_of_date должен быть объектом date")
    old_by_id = previous.by_id()
    new_by_id = current.by_id()
    items: list[EventDelta] = []
    for event_id in sorted(set(old_by_id) | set(new_by_id)):
        before = old_by_id.get(event_id)
        after = new_by_id.get(event_id)
        changes: list[FieldChange] = []
        if before is None:
            kind = ChangeKind.ADDED
        elif after is None:
            kind = ChangeKind.REMOVED
        else:
            for field_name, label in TRACKED_FIELDS:
                old_value = getattr(before, field_name)
                new_value = getattr(after, field_name)
                if old_value != new_value:
                    changes.append(
                        FieldChange(
                            field=field_name,
                            label=label,
                            before=format_field_value(field_name, old_value),
                            after=format_field_value(field_name, new_value),
                        )
                    )
            if not changes:
                continue
            kind = ChangeKind.CHANGED
        urgency, reason = _assess_urgency(kind, before, after, as_of)
        items.append(
            EventDelta(
                event_id=event_id,
                kind=kind,
                before=before,
                after=after,
                changes=tuple(changes),
                urgency=urgency,
                urgency_reason=reason,
            )
        )
    items.sort(key=lambda item: (0 if item.urgency is Urgency.HIGH else 1, item.event_id))
    return ScheduleDelta(
        as_of_date=as_of,
        previous_snapshot_date=previous.snapshot_date,
        current_snapshot_date=current.snapshot_date,
        items=tuple(items),
    )
