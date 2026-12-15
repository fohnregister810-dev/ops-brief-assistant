from __future__ import annotations

from datetime import date, time
from typing import Any

import pytest

from ops_brief_assistant.schedule import EventStatus, ScheduleEvent


class FakeClock:
    """Детерминированные часы: каждое обращение возвращает следующее значение."""

    def __init__(self, values: list[float]) -> None:
        self.values = list(values)
        self.calls = 0

    def __call__(self) -> float:
        value = self.values[self.calls]
        self.calls += 1
        return value


@pytest.fixture
def root() -> Any:
    from pathlib import Path

    return Path(__file__).resolve().parents[1]


@pytest.fixture
def make_event() -> Any:
    def _make(**overrides: Any) -> ScheduleEvent:
        data: dict[str, Any] = {
            "event_id": "T-001",
            "title": "Тестовое мероприятие",
            "event_date": date(2026, 12, 20),
            "start_time": time(12, 0),
            "venue": "Демо-площадка",
            "owner": "Команда-А",
            "status": EventStatus.APPROVED,
        }
        data.update(overrides)
        return ScheduleEvent(**data)

    return _make
