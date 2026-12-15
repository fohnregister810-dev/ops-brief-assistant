from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import pytest

from ops_brief_assistant.assistant import AssistantAnswer, validate_assistant_payload
from ops_brief_assistant.config import ConfigError, load_config
from ops_brief_assistant.integrations import (
    GoogleSheetsScheduleAdapter,
    IntegrationError,
    TelegramBotNotifier,
)
from ops_brief_assistant.knowledge import KnowledgeRetriever, load_knowledge_base
from ops_brief_assistant.llm_client import HybridAssistantService, OpenAICompatibleLLMClient
from ops_brief_assistant.schedule import EventStatus, ScheduleError

ROOT = Path(__file__).resolve().parents[1]


def _retriever() -> KnowledgeRetriever:
    return KnowledgeRetriever(load_knowledge_base(ROOT / "knowledge_base"))


def test_config_loads_env_file_and_validates_without_leaking_secrets(tmp_path: Path) -> None:
    env_file = tmp_path / ".env.local"
    env_file.write_text(
        'LLM_BASE_URL="https://llm.invalid/v1"\nLLM_API_KEY=secret-llm-key\nLLM_MODEL=demo-model\n',
        encoding="utf-8",
    )
    cfg = load_config(
        env_file=env_file, environ={"TELEGRAM_BOT_TOKEN": "tg-tok", "TELEGRAM_CHAT_ID": "42"}
    )
    assert cfg.has_llm and cfg.has_telegram and not cfg.has_google_sheets
    cfg.validate_llm()
    cfg.validate_telegram()
    summary = cfg.masked_summary()
    assert summary == {"llm": "configured", "telegram": "configured", "google_sheets": "disabled"}
    assert "secret-llm-key" not in str(summary)

    empty = load_config(environ={})
    with pytest.raises(ConfigError, match="LLM_BASE_URL"):
        empty.validate_llm()
    with pytest.raises(ConfigError, match="TELEGRAM_BOT_TOKEN"):
        empty.validate_telegram()


def test_hybrid_assistant_enforces_guardrails_and_validates_llm_response() -> None:
    llm_calls = 0

    def valid_transport(url, headers, payload, timeout):
        nonlocal llm_calls
        llm_calls += 1
        assert url == "https://llm.invalid/v1/chat/completions"
        assert headers["Authorization"] == "Bearer fake-key"
        content = json.dumps(
            {
                "answer": "Гостевой список закрывают за 48 часов до старта.",
                "source_doc": "03_guest_lists.md",
                "confidence": 0.91,
                "escalate_to_human": False,
                "reason": "Ответ подтверждён регламентом 03_guest_lists.md.",
            },
            ensure_ascii=False,
        )
        return 200, json.dumps({"choices": [{"message": {"content": content}}]})

    client = OpenAICompatibleLLMClient(
        base_url="https://llm.invalid/v1",
        api_key="fake-key",
        model="demo-model",
        transport=valid_transport,
        sleep=lambda _: None,
    )
    service = HybridAssistantService(_retriever(), client)

    # 1. Чувствительный запрос НЕ должен уходить в LLM вообще.
    esc = service.answer("Что делать при травме на площадке?")
    assert esc.escalate_to_human is True and esc.source_doc is None
    assert llm_calls == 0

    # 2. Валидный ответ LLM проходит строгую проверку.
    ok = service.answer("Когда закрывается гостевой список?")
    assert llm_calls == 1
    assert validate_assistant_payload(ok.to_dict()) == []
    assert ok.source_doc == "03_guest_lists.md"
    assert "48 часов" in ok.answer


def test_hybrid_assistant_falls_back_on_hallucinated_source_or_http_failure() -> None:
    def hallucinating_transport(url, headers, payload, timeout):
        content = json.dumps(
            {
                "answer": "Выдуманный ответ",
                "source_doc": "99_nonexistent.md",
                "confidence": 0.99,
                "escalate_to_human": False,
                "reason": "Галлюцинация источника",
            },
            ensure_ascii=False,
        )
        return 200, json.dumps({"choices": [{"message": {"content": content}}]})

    hallucinating_client = OpenAICompatibleLLMClient(
        base_url="https://llm.invalid/v1",
        api_key="fake-key",
        model="demo",
        transport=hallucinating_transport,
        sleep=lambda _: None,
    )
    service = HybridAssistantService(_retriever(), hallucinating_client)
    res = service.answer("Когда закрывается гостевой список?")
    assert res.source_doc == "03_guest_lists.md"
    assert "LLM-фоллбэк" in res.reason

    attempts = 0

    def failing_503(url, headers, payload, timeout):
        nonlocal attempts
        attempts += 1
        return 503, "Service Unavailable"

    failing_client = OpenAICompatibleLLMClient(
        base_url="https://llm.invalid/v1",
        api_key="fake-key",
        model="demo",
        max_attempts=2,
        transport=failing_503,
        sleep=lambda _: None,
    )
    service2 = HybridAssistantService(_retriever(), failing_client)
    res2 = service2.answer("Когда закрывается гостевой список?")
    assert attempts == 2
    assert res2.source_doc == "03_guest_lists.md"
    assert "LLM-фоллбэк" in res2.reason


def test_telegram_notifier_retries_and_masks_errors() -> None:
    calls = 0

    def flaky_transport(url, headers, payload, timeout):
        nonlocal calls
        calls += 1
        if calls == 1:
            return 429, '{"ok": false}'
        return 200, '{"ok": true, "result": {"message_id": 1}}'

    notifier = TelegramBotNotifier(
        "secret-tg-token",
        "123",
        transport=flaky_transport,
        sleep=lambda _: None,
    )
    notifier.send("Сводка изменений")
    assert calls == 2

    bad_notifier = TelegramBotNotifier(
        "secret-tg-token",
        "123",
        transport=lambda u, h, p, t: (401, '{"ok": false}'),
        sleep=lambda _: None,
    )
    with pytest.raises(IntegrationError) as exc_info:
        bad_notifier.send("Сводка")
    assert "secret-tg-token" not in str(exc_info.value)


def test_google_sheets_adapter_reads_schedule_and_appends_log() -> None:
    class FakeWorksheet:
        def __init__(self, rows: list[list[str]]) -> None:
            self._rows = rows
            self.appended: list[list[object]] = []

        def get_all_values(self) -> list[list[str]]:
            return self._rows

        def append_row(self, values):
            self.appended.append(list(values))
            return {"ok": True}

    class FakeSpreadsheet:
        def __init__(self, sheets: dict[str, FakeWorksheet]) -> None:
            self._sheets = sheets

        def worksheet(self, title: str) -> FakeWorksheet:
            return self._sheets[title]

    schedule_ws = FakeWorksheet(
        [
            ["ID", "Мероприятие", "Дата", "Начало", "Площадка", "Ответственный", "Статус"],
            [
                "EV-101",
                "Синтетический форум",
                "2026-12-20",
                "14:00",
                "Зал А",
                "Команда-А",
                "СОГЛАСОВАНО",
            ],
        ]
    )
    log_ws = FakeWorksheet([])
    adapter = GoogleSheetsScheduleAdapter(
        spreadsheet=FakeSpreadsheet({"schedule": schedule_ws, "ops_assistant_log": log_ws})
    )

    snapshot = adapter.read_schedule("schedule", date(2026, 12, 14))
    assert len(snapshot.events) == 1
    assert snapshot.events[0].event_id == "EV-101"
    assert snapshot.events[0].status is EventStatus.APPROVED

    adapter.append_assistant_log(
        "ops_assistant_log",
        timestamp_iso="2026-12-14T10:00:00Z",
        query="Вопрос",
        answer=AssistantAnswer(
            answer="Ответ",
            source_doc="01_event_intake.md",
            confidence=0.88,
            escalate_to_human=False,
            reason="Ок",
        ),
    )
    assert len(log_ws.appended) == 1
    assert log_ws.appended[0][2] is False and log_ws.appended[0][4] == "01_event_intake.md"

    bad_ws = FakeWorksheet([["ID", "Мероприятие"]])
    bad_adapter = GoogleSheetsScheduleAdapter(spreadsheet=FakeSpreadsheet({"bad": bad_ws}))
    with pytest.raises(ScheduleError, match="не хватает колонок"):
        bad_adapter.read_schedule("bad", date(2026, 12, 14))
