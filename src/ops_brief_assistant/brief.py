"""Представление изменений расписания: JSON, Telegram-сводка, Markdown и HTML-бриф."""

from __future__ import annotations

from html import escape
from pathlib import Path

from .schedule import (
    ChangeKind,
    EventDelta,
    ScheduleDelta,
    ScheduleEvent,
    Urgency,
)


def _date_ru(value) -> str:
    return value.strftime("%d.%m.%Y")


def _time_ru(value) -> str:
    return value.strftime("%H:%M")


def _event_params_text(event: ScheduleEvent) -> str:
    return (
        f"Дата: {_date_ru(event.event_date)} | Начало: {_time_ru(event.start_time)} | "
        f"Площадка: {event.venue} | Ответственный: {event.owner} | Статус: {event.status.value}"
    )


def _change_text(item: EventDelta) -> str:
    if item.kind is ChangeKind.ADDED:
        return "Новое мероприятие"
    if item.kind is ChangeKind.REMOVED:
        return "Исключено из нового снимка"
    return "; ".join(
        f"{change.label}: {change.before} -> {change.after}" for change in item.changes
    )


def _md_cell(value: str) -> str:
    # Экранируем HTML и разметку таблицы: Markdown-версия тоже не должна исполнять ввод.
    escaped = escape(value, quote=False)
    return escaped.replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ")


def schedule_changes_payload(delta: ScheduleDelta) -> dict:
    """Канонический JSON для других систем и для проверки в тестах."""
    return {
        "as_of_date": delta.as_of_date.isoformat(),
        "previous_snapshot_date": delta.previous_snapshot_date.isoformat(),
        "current_snapshot_date": delta.current_snapshot_date.isoformat(),
        "summary": {
            "total": delta.total,
            "modified": delta.modified,
            "added": delta.added,
            "removed": delta.removed,
            "urgent": delta.urgent,
            "normal": delta.normal,
        },
        "changes": [
            {
                "event_id": item.event_id,
                "title": item.title,
                "kind": item.kind.value,
                "urgency": item.urgency.value,
                "urgency_reason": item.urgency_reason,
                "changes": [
                    {
                        "field": change.field,
                        "label": change.label,
                        "before": change.before,
                        "after": change.after,
                    }
                    for change in item.changes
                ],
                "before": item.before.to_dict() if item.before is not None else None,
                "after": item.after.to_dict() if item.after is not None else None,
            }
            for item in delta.items
        ],
    }


def format_telegram_digest(delta: ScheduleDelta) -> str:
    """Короткая сводка изменений для Telegram; обычный текст без разметки."""
    lines = [
        f"Сводка изменений расписания на {_date_ru(delta.as_of_date)}",
        (
            f"Снимки: {_date_ru(delta.previous_snapshot_date)} -> "
            f"{_date_ru(delta.current_snapshot_date)}"
        ),
        (
            f"Затронуто мероприятий: {delta.total} | изменено: {delta.modified} | "
            f"добавлено: {delta.added} | удалено: {delta.removed} | срочно: {delta.urgent}"
        ),
        "",
    ]
    if not delta.items:
        lines.append("Изменений в расписании не обнаружено.")
    high = [item for item in delta.items if item.urgency is Urgency.HIGH]
    normal = [item for item in delta.items if item.urgency is Urgency.NORMAL]
    if high:
        lines.append("СРОЧНО:")
        lines.extend(f"- {item.event_id} {item.title}: {_change_text(item)}" for item in high)
        lines.append("")
    if normal:
        lines.append("ПЛАНОВЫЕ ИЗМЕНЕНИЯ:")
        lines.extend(f"- {item.event_id} {item.title}: {_change_text(item)}" for item in normal)
        lines.append("")
    lines.append(f"Подробный бриф: ops_brief_{delta.as_of_date.isoformat()}.md")
    return "\n".join(lines)


def render_brief_markdown(delta: ScheduleDelta) -> str:
    """Самодостаточный операционный бриф в Markdown."""
    lines = [
        f"# Операционный бриф изменений — {_date_ru(delta.as_of_date)}",
        "",
        "> DEMO: только синтетические данные. Документ сформирован автоматически.",
        "",
        (
            f"**Снимки:** {_date_ru(delta.previous_snapshot_date)} -> "
            f"{_date_ru(delta.current_snapshot_date)}  "
        ),
        (
            f"**Затронуто мероприятий:** {delta.total} | **Изменено:** {delta.modified} | "
            f"**Добавлено:** {delta.added} | **Удалено:** {delta.removed} | "
            f"**Срочно:** {delta.urgent}"
        ),
        "",
        "## Сводка изменений",
        "",
        "| Приоритет | Код | Мероприятие | Тип | Что изменилось |",
        "|---|---|---|---|---|",
    ]
    for item in delta.items:
        lines.append(
            f"| {item.urgency.value} | {_md_cell(item.event_id)} | {_md_cell(item.title)} | "
            f"{item.kind.value} | {_md_cell(_change_text(item))} |"
        )
    if not delta.items:
        lines.append("| — | — | — | — | Изменений не обнаружено |")
    lines.append("")
    groups = (
        (
            "Требуют немедленного внимания",
            [item for item in delta.items if item.urgency is Urgency.HIGH],
        ),
        ("Плановые изменения", [item for item in delta.items if item.urgency is Urgency.NORMAL]),
    )
    for heading, items in groups:
        if not items:
            continue
        lines.extend([f"## {heading} ({len(items)})", ""])
        for item in items:
            lines.extend(
                [
                    f"### {_md_cell(item.event_id)} — {_md_cell(item.title)}",
                    "",
                    f"**Тип:** {item.kind.value} | **Приоритет:** {item.urgency.value}",
                    "",
                    f"**Почему:** {_md_cell(item.urgency_reason)}",
                    "",
                ]
            )
            if item.changes:
                lines.append("**Что изменилось:**")
                lines.append("")
                lines.extend(
                    f"- **{change.label}:** {_md_cell(change.before)} -> {_md_cell(change.after)}"
                    for change in item.changes
                )
                lines.append("")
            if item.kind is ChangeKind.ADDED:
                lines.extend(["Это новое мероприятие в текущем снимке.", ""])
            elif item.kind is ChangeKind.REMOVED:
                lines.extend(
                    ["В текущем снимке мероприятия нет: проверьте отмену и уведомите площадку.", ""]
                )
            if item.after is not None:
                lines.extend(
                    [f"**Текущие параметры:** {_md_cell(_event_params_text(item.after))}", ""]
                )
            elif item.before is not None:
                lines.extend(
                    [
                        f"**Параметры до удаления:** {_md_cell(_event_params_text(item.before))}",
                        "",
                    ]
                )
    if not delta.items:
        lines.extend(["## Изменений нет", "", "Оба снимка совпадают по контролируемым полям.", ""])
    lines.extend(
        [
            "---",
            "",
            "Контролируемые поля: " + ", ".join(label for _, label in _tracked_labels()) + ".",
            "Служебные поля вне списка не влияют на бриф.",
            "",
        ]
    )
    return "\n".join(lines)


def _tracked_labels() -> tuple[tuple[str, str], ...]:
    from .schedule import TRACKED_FIELDS

    return TRACKED_FIELDS


def _h(value: object) -> str:
    return escape(str(value), quote=True)


def _load_css() -> str:
    return (Path(__file__).resolve().parent / "static" / "brief.css").read_text(encoding="utf-8")


def render_brief_html(delta: ScheduleDelta) -> str:
    """Автономный HTML без внешних ресурсов; все динамические строки экранированы."""
    title = f"Операционный бриф изменений — {_date_ru(delta.as_of_date)}"
    css = _load_css()
    parts = [
        "<!DOCTYPE html>",
        '<html lang="ru">',
        "<head>",
        '<meta charset="utf-8">',
        '<meta name="viewport" content="width=device-width, initial-scale=1">',
        f"<title>{_h(title)}</title>",
        f"<style>{css}</style>",
        "</head>",
        "<body>",
        '<main class="page"><div class="sheet">',
        "<header>",
        '<div class="eyebrow">DEMO · только синтетические данные</div>',
        f"<h1>{_h(title)}</h1>",
        f'<p class="meta">Снимки: {_date_ru(delta.previous_snapshot_date)} → '
        f"{_date_ru(delta.current_snapshot_date)}</p>",
        '<p class="meta">Изменения найдены автоматически по контролируемым полям расписания.</p>',
        "</header>",
        '<section class="stats" aria-label="Итоги">',
    ]
    for value, label in (
        (delta.total, "затронуто"),
        (delta.modified, "изменено"),
        (delta.added, "добавлено"),
        (delta.removed, "удалено"),
        (delta.urgent, "срочно"),
    ):
        parts.append(f'<div class="stat"><b>{value}</b><span>{_h(label)}</span></div>')
    parts.extend(
        [
            "</section>",
            '<div class="content">',
            "<h2>Сводка изменений</h2>",
            "<table>",
            "<thead><tr><th>Приоритет</th><th>Код</th><th>Мероприятие</th>"
            "<th>Тип</th><th>Что изменилось</th></tr></thead>",
            "<tbody>",
        ]
    )
    for item in delta.items:
        badge = "urgent" if item.urgency is Urgency.HIGH else "normal"
        parts.append(
            f'<tr><td><span class="badge {badge}">{_h(item.urgency.value)}</span></td>'
            f"<td>{_h(item.event_id)}</td><td>{_h(item.title)}</td>"
            f"<td>{_h(item.kind.value)}</td><td>{_h(_change_text(item))}</td></tr>"
        )
    if not delta.items:
        parts.append('<tr><td colspan="5">Изменений не обнаружено.</td></tr>')
    parts.append("</tbody></table>")
    groups = (
        (
            "Требуют немедленного внимания",
            [item for item in delta.items if item.urgency is Urgency.HIGH],
        ),
        ("Плановые изменения", [item for item in delta.items if item.urgency is Urgency.NORMAL]),
    )
    for heading, items in groups:
        if not items:
            continue
        parts.extend([f"<h2>{_h(heading)} ({len(items)})</h2>", '<div class="cards">'])
        for item in items:
            css_class = "urgent" if item.urgency is Urgency.HIGH else "normal"
            urgency_label = _h(item.urgency.value)
            kind_label = _h(item.kind.value)
            parts.extend(
                [
                    f'<article class="card {css_class}">',
                    f'<div><span class="badge {css_class}">{urgency_label}</span>'
                    f'<span class="kind">{kind_label}</span></div>',
                    f"<h3>{_h(item.event_id)} — {_h(item.title)}</h3>",
                    f'<p class="reason"><strong>Почему:</strong> {_h(item.urgency_reason)}</p>',
                ]
            )
            if item.changes:
                parts.append('<ul class="changes">')
                for change in item.changes:
                    parts.append(
                        f"<li><strong>{_h(change.label)}:</strong> "
                        f'<span class="old">{_h(change.before)}</span> → '
                        f'<span class="new">{_h(change.after)}</span></li>'
                    )
                parts.append("</ul>")
            if item.kind is ChangeKind.ADDED:
                parts.append("<p>Это новое мероприятие в текущем снимке.</p>")
            elif item.kind is ChangeKind.REMOVED:
                parts.append(
                    "<p>В текущем снимке мероприятия нет: проверьте отмену "
                    "и уведомите площадку.</p>"
                )
            if item.after is not None:
                current_params = _h(_event_params_text(item.after))
                parts.append(
                    f'<p class="params"><strong>Текущие параметры:</strong> {current_params}</p>'
                )
            elif item.before is not None:
                old_params = _h(_event_params_text(item.before))
                parts.append(
                    f'<p class="params"><strong>Параметры до удаления:</strong> {old_params}</p>'
                )
            parts.append("</article>")
        parts.append("</div>")
    if not delta.items:
        parts.append("<h2>Изменений нет</h2><p>Оба снимка совпадают по контролируемым полям.</p>")
    labels = ", ".join(label for _, label in _tracked_labels())
    note = (
        "Сформировано автоматически в DEMO-режиме. "
        f"Контролируемые поля: {_h(labels)}. "
        "Служебные поля вне списка не влияют на бриф."
    )
    parts.extend(
        [
            f'<p class="note">{note}</p>',
            "</div></div></main></body></html>",
        ]
    )
    return "\n".join(parts) + "\n"
