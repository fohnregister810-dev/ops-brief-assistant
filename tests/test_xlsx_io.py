from __future__ import annotations

from datetime import date, datetime, time

import pytest
from openpyxl import Workbook

from ops_brief_assistant.schedule import EventStatus, ScheduleError, read_schedule_xlsx

HEADERS = ["ID", "Мероприятие", "Дата", "Начало", "Площадка", "Ответственный", "Статус"]


def _write_xlsx(path, headers, rows) -> None:
    workbook = Workbook()
    sheet = workbook.active
    sheet.append(headers)
    for row in rows:
        sheet.append(row)
    workbook.save(path)
    workbook.close()


def _row(**overrides):
    data = {
        "ID": "X-001",
        "Мероприятие": "Тестовая встреча",
        "Дата": date(2026, 12, 20),
        "Начало": time(10, 30),
        "Площадка": "Демо-зал",
        "Ответственный": "Команда-А",
        "Статус": "ЗАПЛАНИРОВАНО",
    }
    data.update(overrides)
    return [data[header] for header in HEADERS]


def test_xlsx_roundtrip_reads_typed_events(tmp_path) -> None:
    path = tmp_path / "schedule.xlsx"
    _write_xlsx(path, HEADERS, [_row(), _row(ID="x-002", Статус="в работе", Начало="09:05")])
    events = read_schedule_xlsx(path)
    assert len(events) == 2
    first = events[0]
    assert first.event_id == "X-001"
    assert first.title == "Тестовая встреча"
    assert first.event_date == date(2026, 12, 20)
    assert first.start_time == time(10, 30)
    assert first.venue == "Демо-зал"
    assert first.owner == "Команда-А"
    assert first.status is EventStatus.PLANNED
    assert events[1].event_id == "X-002"
    assert events[1].status is EventStatus.IN_PROGRESS
    assert events[1].start_time == time(9, 5)


def test_xlsx_accepts_any_column_order_extra_columns_and_blank_rows(tmp_path) -> None:
    path = tmp_path / "reordered.xlsx"
    headers = [
        "Статус",
        "Начало",
        "ID",
        "Дата",
        "Ответственный",
        "Мероприятие",
        "Площадка",
        "Комментарий",
    ]
    row = [
        "СОГЛАСОВАНО",
        "11:15",
        "X-010",
        "2026-12-21",
        "Команда-Б",
        "Встреча",
        "Демо-зал",
        "игнор",
    ]
    _write_xlsx(path, headers, [row, [None] * len(headers), ["", " ", None, "", " ", None, "", ""]])
    events = read_schedule_xlsx(path)
    assert len(events) == 1
    assert events[0].event_id == "X-010"
    assert events[0].status is EventStatus.APPROVED
    assert events[0].start_time == time(11, 15)


def test_xlsx_accepts_datetime_cells_iso_strings_and_excel_fraction_time(tmp_path) -> None:
    path = tmp_path / "coercions.xlsx"
    rows = [
        _row(
            Дата=datetime(2026, 12, 22, 0, 0),
            Начало="08:45",
        ),
        _row(ID="X-002", Дата="2026-12-23", Начало=0.375),
        _row(ID="X-003", Дата=date(2026, 12, 24), Начало="13:00:00"),
    ]
    _write_xlsx(path, HEADERS, rows)
    events = read_schedule_xlsx(path)
    assert events[0].event_date == date(2026, 12, 22) and events[0].start_time == time(8, 45)
    assert events[1].event_date == date(2026, 12, 23) and events[1].start_time == time(9, 0)
    assert events[2].event_date == date(2026, 12, 24) and events[2].start_time == time(13, 0)


@pytest.mark.parametrize(
    ("headers", "message"),
    [
        (["ID", "Мероприятие"], "не хватает колонок"),
        (
            ["ID", "Мероприятие", "Дата", "Начало", "Площадка", "Ответственный", "Статус: иное"],
            "не хватает колонок",
        ),
    ],
)
def test_xlsx_missing_headers_are_reported(tmp_path, headers, message) -> None:
    path = tmp_path / "missing.xlsx"
    _write_xlsx(path, headers, [])
    with pytest.raises(ScheduleError, match=message):
        read_schedule_xlsx(path)


def test_empty_xlsx_is_reported(tmp_path) -> None:
    path = tmp_path / "empty.xlsx"
    Workbook().save(path)
    with pytest.raises(ScheduleError, match="Лист Excel пуст"):
        read_schedule_xlsx(path)


def test_xlsx_row_errors_have_row_number(tmp_path) -> None:
    path = tmp_path / "badrow.xlsx"
    _write_xlsx(path, HEADERS, [_row(), _row(ID="X-002", Статус="ЧЕРНОВИК")])
    with pytest.raises(ScheduleError, match="Строка 3") as raised:
        read_schedule_xlsx(path)
    assert "неизвестный статус" in str(raised.value)


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"ID": None}, "Строка 2"),
        ({"ID": "   "}, "Строка 2"),
        ({"Мероприятие": None}, "Строка 2"),
        ({"Дата": "20.12.2026"}, "дата не распознана"),
        ({"Дата": None}, "поле «Дата»"),
        ({"Начало": "25:99"}, "время не распознано"),
        ({"Начало": None}, "поле «Начало»"),
        ({"Начало": "10:00+03:00"}, "часовой пояс"),
        ({"Статус": None}, "пустой статус"),
    ],
)
def test_xlsx_bad_cells_are_reported(tmp_path, overrides, message) -> None:
    path = tmp_path / "badcell.xlsx"
    _write_xlsx(path, HEADERS, [_row(**overrides)])
    with pytest.raises(ScheduleError, match=message):
        read_schedule_xlsx(path)


def test_xlsx_duplicate_ids_are_rejected(tmp_path) -> None:
    path = tmp_path / "duplicate.xlsx"
    _write_xlsx(path, HEADERS, [_row(), _row()])
    with pytest.raises(ScheduleError, match="Повторяющийся ID"):
        read_schedule_xlsx(path)


def test_missing_xlsx_file_raises_os_error_or_excel_error(tmp_path) -> None:
    with pytest.raises(FileNotFoundError):
        read_schedule_xlsx(tmp_path / "no-such.xlsx")
