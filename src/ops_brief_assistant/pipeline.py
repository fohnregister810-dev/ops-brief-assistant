"""Офлайн-сценарий демо: снимки -> дифф -> брифы -> Telegram и RAG-ответы -> метрики."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TextIO

from .assistant import (
    AssistantLogEntry,
    AssistantService,
    summarize_log,
)
from .brief import (
    format_telegram_digest,
    render_brief_html,
    render_brief_markdown,
    schedule_changes_payload,
)
from .knowledge import KnowledgeRetriever, load_knowledge_base
from .notifier import DemoTelegramNotifier
from .schedule import ScheduleDelta, diff_snapshots, load_snapshot_json

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class DemoDataError(ValueError):
    """Некорректный набор демо-вопросов."""


@dataclass(frozen=True, slots=True)
class DemoRunResult:
    delta: ScheduleDelta
    changes_path: Path
    brief_md_path: Path
    brief_html_path: Path
    results_path: Path
    metrics_path: Path
    entries: tuple[AssistantLogEntry, ...]
    metrics: dict[str, int | float]
    telegram_message: str


def write_text_atomic(path: Path, text: str) -> Path:
    """Записать UTF-8 через временный файл рядом и атомарный os.replace."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temp_name = tempfile.mkstemp(
        prefix=f".{target.name}.", suffix=".tmp", dir=target.parent
    )
    temp_path = Path(temp_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as stream:
            stream.write(text)
        os.replace(temp_path, target)
    except Exception:
        temp_path.unlink(missing_ok=True)
        raise
    return target


def write_json_atomic(path: Path, payload: object) -> Path:
    text = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    return write_text_atomic(path, text)


def load_demo_queries(path: Path) -> tuple[tuple[str, str], ...]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or not isinstance(payload.get("queries"), list):
        raise DemoDataError("Файл вопросов должен содержать список queries")
    result: list[tuple[str, str]] = []
    seen: set[str] = set()
    for index, raw in enumerate(payload["queries"], start=1):
        if not isinstance(raw, dict):
            raise DemoDataError(f"Вопрос #{index} должен быть объектом")
        query_id = raw.get("query_id")
        text = raw.get("text")
        if not isinstance(query_id, str) or not query_id.strip():
            raise DemoDataError(f"Вопрос #{index}: пустой query_id")
        if not isinstance(text, str) or not text.strip():
            raise DemoDataError(f"{query_id}: пустой текст вопроса")
        if query_id in seen:
            raise DemoDataError(f"Повторяющийся query_id: {query_id}")
        seen.add(query_id)
        result.append((query_id.strip(), text.strip()))
    return tuple(result)


def _section(title: str) -> str:
    return f"\n--- {title} ---"


def run_demo(
    output_dir: Path,
    *,
    project_root: Path = PROJECT_ROOT,
    stream: TextIO | None = None,
    clock: Callable[[], float] = time.perf_counter,
    min_confidence: float = 0.55,
) -> DemoRunResult:
    """Полный офлайн-прогон. Сеть, Telegram API, LLM API и .env не используются."""
    out_stream = stream if stream is not None else sys.stdout
    root = Path(project_root)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    data_dir = root / "demo_data"

    previous = load_snapshot_json(data_dir / "schedule_previous.json")
    current = load_snapshot_json(data_dir / "schedule_current.json")
    delta = diff_snapshots(previous, current, as_of_date=current.snapshot_date)
    day = delta.as_of_date.isoformat()

    changes_path = write_json_atomic(
        output / f"schedule_changes_{day}.json", schedule_changes_payload(delta)
    )
    brief_md_path = write_text_atomic(output / f"ops_brief_{day}.md", render_brief_markdown(delta))
    brief_html_path = write_text_atomic(output / f"ops_brief_{day}.html", render_brief_html(delta))

    print("=" * 104, file=out_stream)
    print(
        "OPS BRIEF ASSISTANT | DEMO | синтетические данные, внешние сервисы не вызываются",
        file=out_stream,
    )
    print(
        f"Дата формирования: {delta.as_of_date:%d.%m.%Y} | снимки: "
        f"{delta.previous_snapshot_date:%d.%m.%Y} -> {delta.current_snapshot_date:%d.%m.%Y}",
        file=out_stream,
    )
    print(
        f"Затронуто мероприятий: {delta.total} | изменено: {delta.modified} | "
        f"добавлено: {delta.added} | удалено: {delta.removed} | срочно: {delta.urgent}",
        file=out_stream,
    )
    print(_section("СОБЫТИЯ РАСПИСАНИЯ"), file=out_stream)
    for item in delta.items:
        details = (
            "; ".join(
                f"{change.label}: {change.before} -> {change.after}" for change in item.changes
            )
            if item.changes
            else item.kind.value
        )
        print(
            f"[{item.urgency.value}] {item.event_id} {item.title} | {item.kind.value} | {details}",
            file=out_stream,
        )
    print("", file=out_stream)
    telegram_message = format_telegram_digest(delta)
    DemoTelegramNotifier(out_stream).send(telegram_message)

    chunks = load_knowledge_base(root / "knowledge_base")
    service = AssistantService(
        KnowledgeRetriever(chunks), min_confidence=min_confidence, clock=clock
    )
    queries = load_demo_queries(data_dir / "assistant_queries.json")
    entries = service.run_batch(queries)
    metrics = summarize_log(entries)

    print(_section("RAG-АССИСТЕНТ ПО БАЗЕ ЗНАНИЙ (ЛОКАЛЬНЫЙ, БЕЗ LLM)"), file=out_stream)
    for entry in entries:
        print(f"[{entry.query_id}] {entry.query}", file=out_stream)
        print(json.dumps(entry.answer.to_dict(), ensure_ascii=False), file=out_stream)

    print(_section("МЕТРИКИ КАЧЕСТВА"), file=out_stream)
    print(
        f"Автоответов: {metrics['auto_resolved']}/{metrics['total_queries']} "
        f"({float(metrics['auto_resolved_rate']) * 100:.1f}%) | "
        f"Эскалаций: {metrics['escalated']}/{metrics['total_queries']} "
        f"({float(metrics['escalation_rate']) * 100:.1f}%) | "
        f"Средняя задержка: {metrics['latency_ms']} мс",
        file=out_stream,
    )

    results_payload = {
        "demo": True,
        "as_of_date": day,
        "entries": [entry.to_dict() for entry in entries],
    }
    results_path = write_json_atomic(output / f"assistant_results_{day}.json", results_payload)
    metrics_payload = {"demo": True, "as_of_date": day, **metrics}
    metrics_path = write_json_atomic(output / f"assistant_metrics_{day}.json", metrics_payload)

    return DemoRunResult(
        delta=delta,
        changes_path=changes_path,
        brief_md_path=brief_md_path,
        brief_html_path=brief_html_path,
        results_path=results_path,
        metrics_path=metrics_path,
        entries=tuple(entries),
        metrics=metrics,
        telegram_message=telegram_message,
    )
