from __future__ import annotations

import json
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path

import pytest

from ops_brief_assistant.schedule import (
    ChangeKind,
    EventStatus,
    ScheduleError,
    ScheduleSnapshot,
    Urgency,
    diff_snapshots,
    format_field_value,
    load_snapshot_json,
    parse_event,
)


def _demo_snapshots(root: Path) -> tuple[ScheduleSnapshot, ScheduleSnapshot]:
    data = root / "demo_data"
    return (
        load_snapshot_json(data / "schedule_previous.json"),
        load_snapshot_json(data / "schedule_current.json"),
    )


def test_demo_snapshots_load(root) -> None:
    previous, current = _demo_snapshots(root)
    assert previous.snapshot_date == date(2026, 12, 10)
    assert current.snapshot_date == date(2026, 12, 14)
    assert len(previous.events) == 6 and len(current.events) == 6
    assert len(previous.by_id()) == 6
    assert previous.events[0].event_id == "EV-001"
    assert previous.events[0].venue.startswith("Демо-")
    assert current.events[-1].event_id == "EV-007"


def test_demo_diff_counts_and_risk_order(root) -> None:
    previous, current = _demo_snapshots(root)
    delta = diff_snapshots(previous, current)
    assert delta.as_of_date == date(2026, 12, 14)
    assert delta.previous_snapshot_date == date(2026, 12, 10)
    assert delta.current_snapshot_date == date(2026, 12, 14)
    assert delta.total == 6
    assert delta.modified == 4
    assert delta.added == 1
    assert delta.removed == 1
    assert delta.urgent == 4
    assert delta.normal == 2
    assert [item.event_id for item in delta.items] == [
        "EV-002",
        "EV-003",
        "EV-006",
        "EV-007",
        "EV-001",
        "EV-005",
    ]
    assert "EV-004" not in [item.event_id for item in delta.items]


def test_demo_diff_exact_changes(root) -> None:
    previous, current = _demo_snapshots(root)
    items = {item.event_id: item for item in diff_snapshots(previous, current).items}

    date_and_venue = items["EV-001"]
    assert date_and_venue.kind is ChangeKind.CHANGED
    assert date_and_venue.urgency is Urgency.NORMAL
    assert [(c.label, c.before, c.after) for c in date_and_venue.changes] == [
        ("Дата", "19.12.2026", "20.12.2026"),
        ("Площадка", "Демо-павильон «Горизонт»", "Демо-пространство «Орбита»"),
    ]
    assert date_and_venue.title == "Фестиваль «Северный свет»"

    owner_and_status = items["EV-002"]
    assert owner_and_status.urgency is Urgency.HIGH
    assert [(c.label, c.before, c.after) for c in owner_and_status.changes] == [
        ("Ответственный", "Команда-Б", "Команда-В"),
        ("Статус", "В РАБОТЕ", "СОГЛАСОВАНО"),
    ]
    assert "17.12.2026" in owner_and_status.urgency_reason
    assert "трёхдневное окно" in owner_and_status.urgency_reason

    cancelled = items["EV-003"]
    assert cancelled.urgency is Urgency.HIGH
    assert [(c.label, c.before, c.after) for c in cancelled.changes] == [
        ("Статус", "СОГЛАСОВАНО", "ОТМЕНЕНО")
    ]
    assert "ОТМЕНЕНО" in cancelled.urgency_reason

    time_and_date = items["EV-005"]
    assert time_and_date.kind is ChangeKind.CHANGED
    assert time_and_date.urgency is Urgency.NORMAL
    assert [(c.label, c.before, c.after) for c in time_and_date.changes] == [
        ("Дата", "27.12.2026", "26.12.2026"),
        ("Начало", "10:00", "09:00"),
    ]

    removed = items["EV-006"]
    assert removed.kind is ChangeKind.REMOVED
    assert removed.urgency is Urgency.HIGH
    assert removed.before is not None and removed.after is None
    assert removed.changes == ()
    assert removed.title == "Открытый микрофон «Тихий вечер»"
    assert "исчезло из нового снимка" in removed.urgency_reason

    added = items["EV-007"]
    assert added.kind is ChangeKind.ADDED
    assert added.urgency is Urgency.HIGH
    assert added.before is None and added.after is not None
    assert added.changes == ()
    assert added.title == "Новогодняя лаборатория для детей"
    assert "трёхдневное окно" in added.urgency_reason


def test_identical_snapshots_produce_no_noise(make_event) -> None:
    snapshot = ScheduleSnapshot(date(2026, 12, 14), (make_event(),))
    delta = diff_snapshots(snapshot, snapshot)
    assert delta.items == ()
    assert (delta.total, delta.added, delta.removed, delta.modified) == (0, 0, 0, 0)
    assert (delta.urgent, delta.normal) == (0, 0)


def test_all_tracked_fields_are_detected(make_event) -> None:
    before = make_event()
    after = make_event(
        title="Новое название",
        event_date=date(2026, 12, 21),
        start_time=time(13, 30),
        venue="Другая площадка",
        owner="Команда-Б",
        status=EventStatus.IN_PROGRESS,
    )
    delta = diff_snapshots(
        ScheduleSnapshot(date(2026, 12, 13), (before,)),
        ScheduleSnapshot(date(2026, 12, 14), (after,)),
    )
    item = delta.items[0]
    assert [change.field for change in item.changes] == [
        "title",
        "event_date",
        "start_time",
        "venue",
        "owner",
        "status",
    ]
    assert [change.label for change in item.changes] == [
        "Название",
        "Дата",
        "Начало",
        "Площадка",
        "Ответственный",
        "Статус",
    ]


@pytest.mark.parametrize(
    ("new_date", "expected"),
    [
        (date(2026, 12, 16), Urgency.HIGH),
        (date(2026, 12, 17), Urgency.HIGH),
        (date(2026, 12, 18), Urgency.NORMAL),
        (date(2026, 12, 24), Urgency.NORMAL),
    ],
)
def test_urgency_three_day_window_inclusive(make_event, new_date: date, expected: Urgency) -> None:
    old = make_event(event_date=date(2027, 1, 10))
    new = make_event(event_date=new_date)
    delta = diff_snapshots(
        ScheduleSnapshot(date(2026, 12, 10), (old,)),
        ScheduleSnapshot(date(2026, 12, 14), (new,)),
        as_of_date=date(2026, 12, 14),
    )
    assert delta.items[0].urgency is expected


def test_far_cancellation_and_removal_are_still_urgent(make_event) -> None:
    before_cancel = make_event(event_id="FAR-1", event_date=date(2027, 2, 1))
    after_cancel = make_event(
        event_id="FAR-1", event_date=date(2027, 2, 1), status=EventStatus.CANCELLED
    )
    removed = make_event(event_id="FAR-2", event_date=date(2027, 3, 1))
    previous = ScheduleSnapshot(date(2026, 12, 10), (before_cancel, removed))
    current = ScheduleSnapshot(date(2026, 12, 14), (after_cancel,))
    delta = diff_snapshots(previous, current)
    assert [(item.event_id, item.urgency) for item in delta.items] == [
        ("FAR-1", Urgency.HIGH),
        ("FAR-2", Urgency.HIGH),
    ]
    added = make_event(event_id="NEW-FAR", event_date=date(2027, 1, 20))
    added_delta = diff_snapshots(
        ScheduleSnapshot(date(2026, 12, 14), ()),
        ScheduleSnapshot(date(2026, 12, 14), (added,)),
    )
    assert added_delta.items[0].urgency is Urgency.NORMAL


def test_event_id_is_normalized_and_validated(make_event) -> None:
    event = make_event(event_id="  ev-77  ", title="  Название  ")
    assert event.event_id == "EV-77" and event.title == "Название"
    with pytest.raises(ScheduleError):
        make_event(event_id="EV 77")
    with pytest.raises(ScheduleError):
        make_event(event_id="   ")
    with pytest.raises(ScheduleError):
        make_event(title="   ")
    with pytest.raises(ScheduleError):
        make_event(venue="")
    with pytest.raises(ScheduleError):
        make_event(owner="")


@pytest.mark.parametrize(
    "overrides",
    [
        {"event_date": datetime(2026, 12, 20, 10, 0)},
        {"event_date": "2026-12-20"},
        {"start_time": time(12, 0, tzinfo=UTC)},
        {"start_time": "12:00"},
        {"status": "СОГЛАСОВАНО"},
        {"status": "НЕИЗВЕСТНО"},
    ],
)
def test_event_rejects_wrong_types(make_event, overrides: dict) -> None:
    with pytest.raises(ScheduleError):
        make_event(**overrides)


def test_snapshot_rejects_duplicates_and_wrong_date(make_event) -> None:
    with pytest.raises(ScheduleError, match="Повторяющийся"):
        ScheduleSnapshot(date(2026, 12, 14), (make_event(), make_event(event_id="t-001")))
    with pytest.raises(ScheduleError):
        ScheduleSnapshot(datetime(2026, 12, 14), ())
    with pytest.raises(ScheduleError):
        ScheduleSnapshot("2026-12-14", ())  # type: ignore[arg-type]


def test_parse_event_requires_fields_and_known_values() -> None:
    valid = {
        "event_id": "EV-9",
        "title": "Название",
        "event_date": "2026-12-20",
        "start_time": "09:30",
        "venue": "Площадка",
        "owner": "Команда-А",
        "status": "в работе",
    }
    event = parse_event(valid)
    assert event.status is EventStatus.IN_PROGRESS and event.start_time == time(9, 30)
    with pytest.raises(ScheduleError, match="не хватает полей"):
        parse_event({k: v for k, v in valid.items() if k != "owner"})
    with pytest.raises(ScheduleError, match="ГГГГ-ММ-ДД"):
        parse_event({**valid, "event_date": "20.12.2026"})
    with pytest.raises(ScheduleError, match="ЧЧ:ММ"):
        parse_event({**valid, "start_time": "25:99"})
    with pytest.raises(ScheduleError, match="неизвестный статус"):
        parse_event({**valid, "status": "ЧЕРНОВИК"})
    with pytest.raises(ScheduleError, match="часовой пояс"):
        parse_event({**valid, "start_time": "09:30+03:00"})


@pytest.mark.parametrize(
    ("content", "message"),
    [
        ("{not json", "Некорректный JSON"),
        ("[]", "Корень"),
        ('{"events": []}', "snapshot_date"),
        ('{"snapshot_date":"2026-12-14"}', "snapshot_date"),
        ('{"snapshot_date":"14.12.2026","events":[]}', "ГГГГ-ММ-ДД"),
        ('{"snapshot_date":"2026-12-14","events":[42]}', "объектом"),
    ],
)
def test_load_snapshot_json_reports_bad_input(tmp_path, content: str, message: str) -> None:
    path = tmp_path / "bad.json"
    path.write_text(content, encoding="utf-8")
    with pytest.raises(ScheduleError, match=message):
        load_snapshot_json(path)


def test_load_snapshot_json_rejects_duplicate_ids(tmp_path) -> None:
    event = {
        "event_id": "DUP",
        "title": "Имя",
        "event_date": "2026-12-20",
        "start_time": "10:00",
        "venue": "Площадка",
        "owner": "Команда-А",
        "status": "ЗАПЛАНИРОВАНО",
    }
    path = tmp_path / "dup.json"
    path.write_text(
        json.dumps({"snapshot_date": "2026-12-14", "events": [event, event]}, ensure_ascii=False),
        encoding="utf-8",
    )
    with pytest.raises(ScheduleError, match="Повторяющийся"):
        load_snapshot_json(path)


def test_format_field_value_and_to_dict(make_event) -> None:
    event = make_event(event_date=date(2026, 12, 20), start_time=time(9, 5))
    assert format_field_value("event_date", event.event_date) == "20.12.2026"
    assert format_field_value("start_time", event.start_time) == "09:05"
    assert format_field_value("status", event.status) == "СОГЛАСОВАНО"
    assert format_field_value("owner", event.owner) == "Команда-А"
    assert event.to_dict() == {
        "event_id": "T-001",
        "title": "Тестовое мероприятие",
        "event_date": "2026-12-20",
        "start_time": "09:05",
        "venue": "Демо-площадка",
        "owner": "Команда-А",
        "status": "СОГЛАСОВАНО",
    }
    with pytest.raises((AttributeError, TypeError)):
        event.title = "нельзя"  # type: ignore[misc]


def test_datetime_and_time_formatting_edge_boundary() -> None:
    assert format_field_value("x", datetime(2026, 12, 14, 23, 59)) == "14.12.2026 23:59"
    snapshot_date = date(2026, 12, 14) + timedelta(days=3)
    assert snapshot_date == date(2026, 12, 17)
