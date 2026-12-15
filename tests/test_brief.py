from __future__ import annotations

import json
from datetime import date, time

from ops_brief_assistant.brief import (
    format_telegram_digest,
    render_brief_html,
    render_brief_markdown,
    schedule_changes_payload,
)
from ops_brief_assistant.schedule import (
    ScheduleSnapshot,
    diff_snapshots,
    load_snapshot_json,
)


def _delta(root):
    data = root / "demo_data"
    return diff_snapshots(
        load_snapshot_json(data / "schedule_previous.json"),
        load_snapshot_json(data / "schedule_current.json"),
    )


def test_changes_payload_is_complete_and_json_serializable(root) -> None:
    delta = _delta(root)
    payload = schedule_changes_payload(delta)
    assert payload["as_of_date"] == "2026-12-14"
    assert payload["previous_snapshot_date"] == "2026-12-10"
    assert payload["current_snapshot_date"] == "2026-12-14"
    assert payload["summary"] == {
        "total": 6,
        "modified": 4,
        "added": 1,
        "removed": 1,
        "urgent": 4,
        "normal": 2,
    }
    assert [item["event_id"] for item in payload["changes"]] == [
        "EV-002",
        "EV-003",
        "EV-006",
        "EV-007",
        "EV-001",
        "EV-005",
    ]
    by_id = {item["event_id"]: item for item in payload["changes"]}
    assert by_id["EV-001"]["urgency"] == "ПЛАНОВО"
    assert by_id["EV-001"]["changes"] == [
        {
            "field": "event_date",
            "label": "Дата",
            "before": "19.12.2026",
            "after": "20.12.2026",
        },
        {
            "field": "venue",
            "label": "Площадка",
            "before": "Демо-павильон «Горизонт»",
            "after": "Демо-пространство «Орбита»",
        },
    ]
    assert by_id["EV-006"]["after"] is None
    assert by_id["EV-006"]["before"]["event_date"] == "2026-12-18"
    assert by_id["EV-007"]["before"] is None
    assert by_id["EV-007"]["after"]["status"] == "ЗАПЛАНИРОВАНО"
    assert json.loads(json.dumps(payload, ensure_ascii=False)) == payload


def test_telegram_digest_has_urgent_and_planned_sections(root) -> None:
    message = format_telegram_digest(_delta(root))
    assert message.startswith("Сводка изменений расписания на 14.12.2026")
    assert "Снимки: 10.12.2026 -> 14.12.2026" in message
    assert (
        "Затронуто мероприятий: 6 | изменено: 4 | добавлено: 1 | удалено: 1 | срочно: 4" in message
    )
    urgent_part = message.split("СРОЧНО:", 1)[1].split("ПЛАНОВЫЕ ИЗМЕНЕНИЯ:", 1)[0]
    for expected in (
        (
            "- EV-002 Благотворительный вечер «Тёплый декабрь»: "
            "Ответственный: Команда-Б -> Команда-В; Статус: В РАБОТЕ -> СОГЛАСОВАНО"
        ),
        "- EV-003 Семейный мастер-класс «Бумажные города»: Статус: СОГЛАСОВАНО -> ОТМЕНЕНО",
        "- EV-006 Открытый микрофон «Тихий вечер»: Исключено из нового снимка",
        "- EV-007 Новогодняя лаборатория для детей: Новое мероприятие",
    ):
        assert expected in urgent_part
    assert "EV-001" not in urgent_part
    planned_part = message.split("ПЛАНОВЫЕ ИЗМЕНЕНИЯ:", 1)[1]
    assert (
        "EV-001 Фестиваль «Северный свет»: Дата: 19.12.2026 -> 20.12.2026; "
        "Площадка: Демо-павильон «Горизонт» -> Демо-пространство «Орбита»" in planned_part
    )
    assert (
        "EV-005 Зимняя ярмарка ремёсел: Дата: 27.12.2026 -> 26.12.2026; Начало: 10:00 -> 09:00"
        in planned_part
    )
    assert message.endswith("Подробный бриф: ops_brief_2026-12-14.md")


def test_markdown_brief_contains_summary_table_and_all_cards(root) -> None:
    text = render_brief_markdown(_delta(root))
    assert text.startswith("# Операционный бриф изменений — 14.12.2026")
    assert "DEMO: только синтетические данные" in text
    assert (
        "**Затронуто мероприятий:** 6 | **Изменено:** 4 | **Добавлено:** 1 | "
        "**Удалено:** 1 | **Срочно:** 4" in text
    )
    assert "| Приоритет | Код | Мероприятие | Тип | Что изменилось |" in text
    assert "| СРОЧНО | EV-002 |" in text and "| ПЛАНОВО | EV-001 |" in text
    assert "## Требуют немедленного внимания (4)" in text
    assert "## Плановые изменения (2)" in text
    assert "### EV-003 — Семейный мастер-класс «Бумажные города»" in text
    assert "**Тип:** ИЗМЕНЕНО | **Приоритет:** СРОЧНО" in text
    assert "**Статус:** СОГЛАСОВАНО -> ОТМЕНЕНО" in text
    assert "**Ответственный:** Команда-Б -> Команда-В" in text
    assert r"**Текущие параметры:** Дата: 17.12.2026 \| Начало: 18:30" in text
    assert "В текущем снимке мероприятия нет: проверьте отмену и уведомите площадку." in text
    assert r"**Параметры до удаления:** Дата: 18.12.2026 \| Начало: 19:30" in text
    assert "Это новое мероприятие в текущем снимке." in text
    assert r"**Текущие параметры:** Дата: 15.12.2026 \| Начало: 15:00" in text
    assert "Новое состояние" not in text
    assert "None" not in text


def test_html_brief_is_self_contained_and_contains_expected_structure(root) -> None:
    html = render_brief_html(_delta(root))
    assert html.startswith("<!DOCTYPE html>")
    assert '<html lang="ru">' in html and '<meta charset="utf-8">' in html
    assert "<title>Операционный бриф изменений — 14.12.2026</title>" in html
    assert "<style>" in html and "--navy: #17365d" in html
    assert "<link" not in html and "<script" not in html
    assert "http://" not in html and "https://" not in html
    assert "ОПЕРАЦИОННЫЙ" in html.upper()
    assert "Требуют немедленного внимания (4)" in html
    assert "Плановые изменения (2)" in html
    assert 'class="badge urgent">СРОЧНО</span>' in html
    assert 'class="badge normal">ПЛАНОВО</span>' in html
    assert 'class="card urgent"' in html and 'class="card normal"' in html
    assert "EV-002" in html and "EV-007" in html and "EV-005" in html
    assert "Демо-пространство «Орбита»" in html
    assert "Сформировано автоматически в DEMO-режиме" in html
    assert html.count("<article") == 6
    assert html.rstrip().endswith("</html>")


def _custom_delta(make_event):
    old = make_event(
        event_id="X-1",
        title="Старое имя",
        event_date=date(2026, 12, 15),
        start_time=time(10, 0),
        venue="Демо-зал",
    )
    new = make_event(
        event_id="X-1",
        title='<script>alert("x")</script> | "Труба" & <b>',
        event_date=date(2026, 12, 16),
        start_time=time(10, 0),
        venue='Демо-зал <i> & "кавычки"',
    )
    return diff_snapshots(
        ScheduleSnapshot(date(2026, 12, 14), (old,)),
        ScheduleSnapshot(date(2026, 12, 14), (new,)),
    )


def test_dynamic_values_are_escaped_in_html_and_markdown(make_event) -> None:
    delta = _custom_delta(make_event)
    html = render_brief_html(delta)
    assert "<script>alert" not in html
    assert "<script>" not in html
    assert (
        "&lt;script&gt;alert(&quot;x&quot;)&lt;/script&gt; | &quot;Труба&quot; &amp; &lt;b&gt;"
        in html
    )
    assert "Демо-зал &lt;i&gt; &amp; &quot;кавычки&quot;" in html
    markdown = render_brief_markdown(delta)
    assert "<script>" not in markdown
    assert '&lt;script&gt;alert("x")&lt;/script&gt; \\| "Труба" &amp; &lt;b&gt;' in markdown
    assert 'Демо-зал &lt;i&gt; &amp; "кавычки"' in markdown


def test_empty_delta_messages(make_event) -> None:
    snapshot = ScheduleSnapshot(date(2026, 12, 14), (make_event(),))
    delta = diff_snapshots(snapshot, snapshot)
    assert "Изменений в расписании не обнаружено." in format_telegram_digest(delta)
    assert "СРОЧНО:" not in format_telegram_digest(delta)
    markdown = render_brief_markdown(delta)
    assert "## Изменений нет" in markdown and "Оба снимка совпадают" in markdown
    html = render_brief_html(delta)
    assert "Изменений не обнаружено." in html and "Изменений нет" in html and "<article" not in html
