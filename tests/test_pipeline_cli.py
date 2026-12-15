from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
from io import StringIO
from pathlib import Path

import pytest
from conftest import FakeClock

from ops_brief_assistant.assistant import validate_assistant_payload
from ops_brief_assistant.cli import main
from ops_brief_assistant.pipeline import (
    DemoDataError,
    load_demo_queries,
    run_demo,
    write_json_atomic,
    write_text_atomic,
)

ROOT = Path(__file__).resolve().parents[1]
EXPECTED_FILES = {
    "ops_brief_2026-12-14.md",
    "ops_brief_2026-12-14.html",
    "schedule_changes_2026-12-14.json",
    "assistant_results_2026-12-14.json",
    "assistant_metrics_2026-12-14.json",
}


def _clock() -> FakeClock:
    return FakeClock([value * 0.001 for value in range(40)])


def test_run_demo_creates_all_artifacts_and_returns_result(tmp_path) -> None:
    stream = StringIO()
    result = run_demo(tmp_path / "demo", stream=stream, clock=_clock())
    assert {path.name for path in (tmp_path / "demo").iterdir()} == EXPECTED_FILES
    assert result.changes_path.name == "schedule_changes_2026-12-14.json"
    assert result.brief_md_path.name == "ops_brief_2026-12-14.md"
    assert result.brief_html_path.name == "ops_brief_2026-12-14.html"
    assert result.results_path.name == "assistant_results_2026-12-14.json"
    assert result.metrics_path.name == "assistant_metrics_2026-12-14.json"
    assert all(
        path.exists()
        for path in (
            result.changes_path,
            result.brief_md_path,
            result.brief_html_path,
            result.results_path,
            result.metrics_path,
        )
    )
    assert result.delta.total == 6 and result.delta.urgent == 4
    assert len(result.entries) == 8
    assert result.metrics == {
        "total_queries": 8,
        "auto_resolved": 5,
        "escalated": 3,
        "auto_resolved_rate": 0.625,
        "escalation_rate": 0.375,
        "latency_ms": 1.0,
        "latency_max_ms": 1.0,
    }
    assert result.telegram_message == result.telegram_message.strip()
    output = stream.getvalue()
    assert "OPS BRIEF ASSISTANT | DEMO" in output
    assert (
        "Затронуто мероприятий: 6 | изменено: 4 | добавлено: 1 | удалено: 1 | срочно: 4" in output
    )
    assert output.count("[DEMO][Telegram]") == 1
    assert "[DEMO][Telegram] Сводка изменений расписания на 14.12.2026" in output
    assert "--- RAG-АССИСТЕНТ ПО БАЗЕ ЗНАНИЙ (ЛОКАЛЬНЫЙ, БЕЗ LLM) ---" in output
    assert "[Q-005] Что делать при травме на площадке?" in output
    assert "Автоответов: 5/8 (62.5%) | Эскалаций: 3/8 (37.5%) | Средняя задержка: 1.0 мс" in output


def test_artifacts_content_is_consistent(tmp_path) -> None:
    result = run_demo(tmp_path / "out", stream=StringIO(), clock=_clock())
    changes = json.loads(result.changes_path.read_text(encoding="utf-8"))
    assert changes["summary"] == {
        "total": 6,
        "modified": 4,
        "added": 1,
        "removed": 1,
        "urgent": 4,
        "normal": 2,
    }
    assert [item["event_id"] for item in changes["changes"]] == [
        "EV-002",
        "EV-003",
        "EV-006",
        "EV-007",
        "EV-001",
        "EV-005",
    ]

    results = json.loads(result.results_path.read_text(encoding="utf-8"))
    assert results["demo"] is True and results["as_of_date"] == "2026-12-14"
    assert len(results["entries"]) == 8
    for entry in results["entries"]:
        assert set(entry) == {"query_id", "query", "latency_ms", "result"}
        assert entry["latency_ms"] == 1.0
        assert validate_assistant_payload(entry["result"]) == []
    flags = [entry["result"]["escalate_to_human"] for entry in results["entries"]]
    assert flags == [False, False, False, False, True, True, True, False]
    sources = [entry["result"]["source_doc"] for entry in results["entries"]]
    assert sources == [
        "01_event_intake.md",
        "02_venue_and_timing.md",
        "03_guest_lists.md",
        "04_contracts_and_payments.md",
        None,
        None,
        None,
        "04_contracts_and_payments.md",
    ]

    metrics = json.loads(result.metrics_path.read_text(encoding="utf-8"))
    assert metrics == {
        "demo": True,
        "as_of_date": "2026-12-14",
        **result.metrics,
    }
    markdown = result.brief_md_path.read_text(encoding="utf-8")
    html = result.brief_html_path.read_text(encoding="utf-8")
    assert markdown.startswith("# Операционный бриф изменений — 14.12.2026")
    assert html.startswith("<!DOCTYPE html>") and html.rstrip().endswith("</html>")
    assert "Требуют немедленного внимания (4)" in markdown
    assert "Требуют немедленного внимания (4)" in html
    assert b"\r\n" not in result.metrics_path.read_bytes()


def test_demo_is_repeatable_and_overwrites_without_temp_leftovers(tmp_path) -> None:
    first = run_demo(tmp_path / "out", stream=StringIO(), clock=_clock())
    first_md = first.brief_md_path.read_text(encoding="utf-8")
    first_metrics_text = first.metrics_path.read_text(encoding="utf-8")
    second = run_demo(tmp_path / "out", stream=StringIO(), clock=_clock())
    assert second.brief_md_path == first.brief_md_path
    assert second.brief_md_path.read_text(encoding="utf-8") == first_md
    assert second.metrics_path.read_text(encoding="utf-8") == first_metrics_text
    assert {path.name for path in (tmp_path / "out").iterdir()} == EXPECTED_FILES


def test_demo_makes_no_outbound_network_calls(tmp_path, monkeypatch) -> None:
    def deny(*args, **kwargs):
        raise AssertionError("демо не должно открывать сетевые соединения")

    monkeypatch.setattr(socket.socket, "connect", deny)
    monkeypatch.setattr(socket.socket, "connect_ex", deny)
    monkeypatch.setattr(socket, "create_connection", deny)
    monkeypatch.setattr(socket, "getaddrinfo", deny)
    result = run_demo(tmp_path / "offline", stream=StringIO(), clock=_clock())
    assert result.metrics["auto_resolved"] == 5
    assert (tmp_path / "offline" / "assistant_results_2026-12-14.json").exists()


def test_atomic_helpers_write_utf8_and_clean_on_failure(tmp_path) -> None:
    target = write_text_atomic(tmp_path / "a" / "b.txt", "Привет\nмир")
    assert target.read_text(encoding="utf-8") == "Привет\nмир"
    payload_path = write_json_atomic(tmp_path / "payload.json", {"ключ": "значение"})
    assert json.loads(payload_path.read_text(encoding="utf-8")) == {"ключ": "значение"}
    assert not list(tmp_path.glob(".*.tmp"))
    # Если цель — существующий каталог, os.replace не сможет её заменить,
    # а временный файл должен быть убран.
    directory_target = tmp_path / "is-dir"
    directory_target.mkdir()
    with pytest.raises(OSError):
        write_text_atomic(directory_target, "не записать")
    assert directory_target.is_dir()
    assert not list(tmp_path.glob(".*.tmp"))


@pytest.mark.parametrize(
    ("payload", "message"),
    [
        ({}, "список queries"),
        ({"queries": "нет"}, "список queries"),
        ({"queries": [42]}, "должен быть объектом"),
        ({"queries": [{"query_id": "", "text": "Есть"}]}, "пустой query_id"),
        ({"queries": [{"query_id": "Q", "text": "   "}]}, "пустой текст"),
        (
            {"queries": [{"query_id": "Q", "text": "Один"}, {"query_id": "Q", "text": "Два"}]},
            "Повторяющийся",
        ),
    ],
)
def test_load_demo_queries_rejects_bad_shape(tmp_path, payload, message) -> None:
    path = tmp_path / "queries.json"
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(DemoDataError, match=message):
        load_demo_queries(path)


def test_load_demo_queries_returns_ordered_pairs(root) -> None:
    pairs = load_demo_queries(root / "demo_data" / "assistant_queries.json")
    assert len(pairs) == 8
    assert pairs[0][0] == "Q-001" and pairs[-1][0] == "Q-008"
    assert all(query_id and text for query_id, text in pairs)


def test_cli_demo_prints_paths_and_creates_files(tmp_path) -> None:
    out, err = StringIO(), StringIO()
    target = tmp_path / "cli-output"
    code = main(["--demo", "--output-dir", str(target)], stream=out, error_stream=err)
    assert code == 0 and err.getvalue() == ""
    text = out.getvalue()
    assert "OPS BRIEF ASSISTANT | DEMO" in text
    assert "Markdown-бриф:" in text and "HTML-бриф:" in text
    assert "Изменения JSON:" in text and "RAG-ответы JSON:" in text and "Метрики JSON:" in text
    assert "Автоответов: 5/8 (62.5%) | Эскалаций: 3/8 (37.5%)" in text
    assert {path.name for path in target.iterdir()} == EXPECTED_FILES


def test_cli_requires_demo_flag(tmp_path) -> None:
    out, err = StringIO(), StringIO()
    code = main(["--output-dir", str(tmp_path / "unused")], stream=out, error_stream=err)
    assert code == 2
    assert "--demo" in out.getvalue()
    assert "требуется --demo" in err.getvalue()
    assert not (tmp_path / "unused").exists()


def test_cli_ask_prints_only_strict_json_and_writes_nothing(tmp_path) -> None:
    out, err = StringIO(), StringIO()
    directory = tmp_path / "must-not-exist"
    code = main(
        ["--demo", "--output-dir", str(directory), "--ask", "Когда закрывается гостевой список?"],
        stream=out,
        error_stream=err,
    )
    assert code == 0 and err.getvalue() == ""
    payload = json.loads(out.getvalue())
    assert validate_assistant_payload(payload) == []
    assert payload["escalate_to_human"] is False
    assert payload["source_doc"] == "03_guest_lists.md"
    assert payload["answer"].startswith("Гостевой список закрывается за 48 часов")
    assert not directory.exists()


def test_cli_ask_escalates_sensitive_and_empty_questions(tmp_path) -> None:
    out = StringIO()
    code = main(["--demo", "--ask", "Что делать при пожаре?"], stream=out, error_stream=StringIO())
    assert code == 0
    payload = json.loads(out.getvalue())
    assert payload["escalate_to_human"] is True and payload["source_doc"] is None
    assert validate_assistant_payload(payload) == []
    out = StringIO()
    code = main(["--demo", "--ask", ""], stream=out, error_stream=StringIO())
    assert code == 0
    payload = json.loads(out.getvalue())
    assert payload["escalate_to_human"] is True and payload["confidence"] == 0.0


def test_cli_reports_output_error_without_traceback(tmp_path) -> None:
    blocked = tmp_path / "blocked-file"
    blocked.write_text("x", encoding="utf-8")
    out, err = StringIO(), StringIO()
    code = main(["--demo", "--output-dir", str(blocked)], stream=out, error_stream=err)
    assert code == 1
    assert out.getvalue() == ""
    assert err.getvalue().startswith("Ошибка:") and "Traceback" not in err.getvalue()


def test_literal_entrypoint_subprocess(tmp_path) -> None:
    directory = tmp_path / "subprocess-output"
    env = dict(os.environ)
    env["PYTHONUTF8"] = "1"
    command = [sys.executable, str(ROOT / "main.py"), "--demo", "--output-dir", str(directory)]
    process = subprocess.run(
        command, cwd=ROOT, env=env, capture_output=True, text=True, encoding="utf-8", timeout=30
    )
    assert process.returncode == 0, process.stderr
    assert process.stderr == ""
    assert "OPS BRIEF ASSISTANT | DEMO" in process.stdout
    assert "Затронуто мероприятий: 6" in process.stdout
    assert "[DEMO][Telegram] Сводка изменений расписания" in process.stdout
    assert '"escalate_to_human": true' in process.stdout
    assert "Автоответов: 5/8 (62.5%) | Эскалаций: 3/8 (37.5%)" in process.stdout
    assert {path.name for path in directory.iterdir()} == EXPECTED_FILES


def test_literal_entrypoint_ask_subprocess(tmp_path) -> None:
    env = dict(os.environ)
    env["PYTHONUTF8"] = "1"
    directory = tmp_path / "not-created"
    process = subprocess.run(
        [
            sys.executable,
            str(ROOT / "main.py"),
            "--demo",
            "--output-dir",
            str(directory),
            "--ask",
            "Кто утверждает оплату подрядчика?",
        ],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=30,
    )
    assert process.returncode == 0, process.stderr
    payload = json.loads(process.stdout)
    assert payload["source_doc"] == "04_contracts_and_payments.md"
    assert payload["escalate_to_human"] is False
    assert not directory.exists()
