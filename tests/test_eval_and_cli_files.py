from __future__ import annotations

import json
from io import StringIO
from pathlib import Path

from openpyxl import Workbook

from ops_brief_assistant.assistant import AssistantService
from ops_brief_assistant.cli import main
from ops_brief_assistant.eval_runner import load_eval_dataset, run_eval
from ops_brief_assistant.knowledge import KnowledgeRetriever, load_knowledge_base

ROOT = Path(__file__).resolve().parents[1]


def test_eval_dataset_passes_with_zero_false_auto_answers(tmp_path: Path) -> None:
    chunks = load_knowledge_base(ROOT / "knowledge_base")
    service = AssistantService(KnowledgeRetriever(chunks))
    cases = load_eval_dataset(ROOT / "demo_data" / "eval_dataset.json")
    assert len(cases) == 24

    report = run_eval(service, cases)
    summary = report.summary
    assert summary["total_cases"] == 24
    assert summary["schema_valid_rate"] == 1.0
    assert summary["false_auto_answers"] == 0
    assert summary["false_auto_answer_rate"] == 0.0
    assert summary["escalation_recall"] == 1.0
    assert summary["decision_accuracy"] >= 0.9
    assert summary["source_accuracy_on_auto"] >= 0.9

    out, err = StringIO(), StringIO()
    code = main(["--eval", "--output-dir", str(tmp_path / "eval")], stream=out, error_stream=err)
    assert code == 0 and err.getvalue() == ""
    assert "EVAL RAG (extractive)" in out.getvalue()
    saved = json.loads((tmp_path / "eval" / "eval_report.json").read_text(encoding="utf-8"))
    assert saved["summary"]["false_auto_answers"] == 0


def test_cli_diff_with_real_xlsx_files(tmp_path: Path) -> None:
    def make_xlsx(path: Path, rows: list[list[object]]) -> None:
        wb = Workbook()
        ws = wb.active
        assert ws is not None
        ws.append(["ID", "Мероприятие", "Дата", "Начало", "Площадка", "Ответственный", "Статус"])
        for row in rows:
            ws.append(row)
        wb.save(path)

    prev_xlsx = tmp_path / "prev.xlsx"
    curr_xlsx = tmp_path / "curr.xlsx"
    make_xlsx(
        prev_xlsx,
        [
            [
                "EV-010",
                "Синтетический концерт",
                "2026-12-16",
                "18:00",
                "Зал 1",
                "Команда-А",
                "В РАБОТЕ",
            ]
        ],
    )
    make_xlsx(
        curr_xlsx,
        [
            [
                "EV-010",
                "Синтетический концерт",
                "2026-12-16",
                "19:00",
                "Зал 2",
                "Команда-А",
                "СОГЛАСОВАНО",
            ]
        ],
    )

    out_dir = tmp_path / "briefs"
    out, err = StringIO(), StringIO()
    code = main(
        [
            "--prev",
            str(prev_xlsx),
            "--curr",
            str(curr_xlsx),
            "--as-of",
            "2026-12-14",
            "--output-dir",
            str(out_dir),
        ],
        stream=out,
        error_stream=err,
    )
    assert code == 0 and err.getvalue() == ""
    assert "[DEMO][Telegram] Сводка изменений расписания на 14.12.2026" in out.getvalue()
    assert (out_dir / "ops_brief_2026-12-14.md").exists()
    assert (out_dir / "ops_brief_2026-12-14.html").exists()
    changes = json.loads((out_dir / "schedule_changes_2026-12-14.json").read_text(encoding="utf-8"))
    assert changes["summary"]["urgent"] == 1
    assert changes["changes"][0]["event_id"] == "EV-010"
