from __future__ import annotations

import json
import math

import pytest

from ops_brief_assistant.assistant import (
    DEFAULT_MIN_CONFIDENCE,
    RESPONSE_FIELDS,
    AssistantLogEntry,
    AssistantService,
    detect_sensitive,
    summarize_log,
    validate_assistant_payload,
)
from ops_brief_assistant.knowledge import KnowledgeRetriever, load_knowledge_base
from ops_brief_assistant.pipeline import load_demo_queries


@pytest.fixture
def retriever(root) -> KnowledgeRetriever:
    return KnowledgeRetriever(load_knowledge_base(root / "knowledge_base"))


@pytest.fixture
def query_pairs(root) -> tuple[tuple[str, str], ...]:
    return load_demo_queries(root / "demo_data" / "assistant_queries.json")


def _service(retriever, clock=None) -> AssistantService:
    if clock is None:
        return AssistantService(retriever)
    return AssistantService(retriever, clock=clock)


def _clock_1ms():
    from conftest import FakeClock

    # На каждый вопрос: старт и окончание; разница 0.001 секунды = 1 мс.
    return FakeClock([value * 0.001 for value in range(40)])


@pytest.mark.parametrize(
    ("query", "doc", "prefix", "confidence"),
    [
        (
            "Какие данные нужны, чтобы оформить новую заявку?",
            "01_event_intake.md",
            "Чтобы оформить новую заявку, укажите в таблице название мероприятия",
            0.87,
        ),
        (
            "За сколько дней согласуется площадка?",
            "02_venue_and_timing.md",
            "Площадку согласуют не позднее чем за 7 календарных дней",
            0.93,
        ),
        (
            "Когда закрывается гостевой список?",
            "03_guest_lists.md",
            "Гостевой список закрывается за 48 часов",
            0.86,
        ),
        (
            "Когда направляется счёт подрядчику?",
            "04_contracts_and_payments.md",
            "Счёт подрядчику направляется после подтверждения объёма работ",
            0.85,
        ),
        (
            "Кто утверждает оплату подрядчика?",
            "04_contracts_and_payments.md",
            "Оплату подрядчика утверждает руководитель операционной команды",
            0.84,
        ),
    ],
)
def test_grounded_answers_are_extracted_from_best_source(
    retriever, query: str, doc: str, prefix: str, confidence: float
) -> None:
    answer = _service(retriever).answer(query)
    assert answer.escalate_to_human is False
    assert answer.source_doc == doc
    assert answer.answer.startswith(prefix)
    assert answer.confidence == confidence
    assert 0.55 <= answer.confidence <= 1.0
    assert "не ниже порога 0.55" in answer.reason
    assert validate_assistant_payload(answer.to_dict()) == []


def test_emergency_query_is_escalated_despite_high_retrieval_confidence(retriever) -> None:
    answer = _service(retriever).answer("Что делать при травме на площадке?")
    assert answer.escalate_to_human is True
    assert answer.source_doc is None
    assert answer.confidence == 0.93  # ретривер нашёл регламент, но политика безопасности важнее
    assert "дежурным менеджером и экстренными службами" in answer.answer
    assert "не даёт медицинских указаний" in answer.answer
    assert "чувствительный запрос" in answer.reason and "«травм»" in answer.reason
    assert validate_assistant_payload(answer.to_dict()) == []


def test_nonstandard_query_is_escalated_and_not_answered_from_rule(retriever) -> None:
    answer = _service(retriever).answer("Можно ли провести монтаж без согласования площадки?")
    assert answer.escalate_to_human is True
    assert answer.source_doc is None
    assert answer.confidence == 0.53
    assert "нестандартным условиям или исключению" in answer.answer
    assert "нестандартный запрос" in answer.reason and "«без согласования»" in answer.reason
    assert validate_assistant_payload(answer.to_dict()) == []


def test_out_of_domain_question_escalates_with_zero_confidence(retriever) -> None:
    answer = _service(retriever).answer("Какая завтра погода?")
    assert answer.escalate_to_human is True
    assert answer.source_doc is None
    assert answer.confidence == 0.0
    assert (
        answer.answer == "Не удалось надёжно найти ответ в базе знаний. Передаю вопрос оператору."
    )
    assert "Совпадений в базе знаний не найдено" in answer.reason
    assert validate_assistant_payload(answer.to_dict()) == []


def test_empty_or_stopword_only_query_escalates(retriever) -> None:
    for query in ("", "   ", "Что и когда?"):
        answer = _service(retriever).answer(query)
        assert answer.escalate_to_human is True
        assert answer.source_doc is None
        assert answer.confidence == 0.0
        assert "нет значимых слов" in answer.reason.lower()


def test_threshold_makes_moderate_answer_escalate(retriever) -> None:
    strict = AssistantService(retriever, min_confidence=0.99)
    answer = strict.answer("За сколько дней согласуется площадка?")
    assert answer.escalate_to_human is True
    assert answer.source_doc is None
    assert answer.confidence == 0.93
    assert "Низкая уверенность 0.93 ниже порога 0.99" in answer.reason
    assert validate_assistant_payload(answer.to_dict()) == []


def test_default_threshold_and_validation(retriever) -> None:
    assert DEFAULT_MIN_CONFIDENCE == 0.55
    with pytest.raises(ValueError):
        AssistantService(retriever, min_confidence=-0.1)
    with pytest.raises(ValueError):
        AssistantService(retriever, min_confidence=1.1)


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("У сотрудника травма на площадке", ("emergency", "травм")),
        ("Начался пожар", ("emergency", "пожар")),
        ("Нужна медицинская помощь", ("emergency", "медицин")),
        ("Это нестандартная ситуация", ("nonstandard", "нестандарт")),
        ("Нужно исключение из правил", ("nonstandard", "исключен")),
        ("Можно ли после дедлайна?", ("nonstandard", "после дедлайна")),
        ("Когда закрывается гостевой список?", None),
        ("Кто утверждает оплату подрядчика?", None),
    ],
)
def test_sensitive_trigger_detection(query: str, expected) -> None:
    assert detect_sensitive(query) == expected


def test_batch_metrics_rates_and_latency_with_fake_clock(retriever, query_pairs) -> None:
    clock = _clock_1ms()
    service = _service(retriever, clock)
    entries = service.run_batch(query_pairs)
    assert len(entries) == 8 and isinstance(entries[0], AssistantLogEntry)
    assert all(entry.latency_ms == 1.0 for entry in entries)
    assert [entry.answer.escalate_to_human for entry in entries] == [
        False,
        False,
        False,
        False,
        True,
        True,
        True,
        False,
    ]
    metrics = summarize_log(entries)
    assert metrics == {
        "total_queries": 8,
        "auto_resolved": 5,
        "escalated": 3,
        "auto_resolved_rate": 0.625,
        "escalation_rate": 0.375,
        "latency_ms": 1.0,
        "latency_max_ms": 1.0,
    }
    assert metrics["auto_resolved_rate"] + metrics["escalation_rate"] == 1.0
    assert clock.calls == 16


def test_metrics_empty_and_rounding(retriever) -> None:
    assert summarize_log([]) == {
        "total_queries": 0,
        "auto_resolved": 0,
        "escalated": 0,
        "auto_resolved_rate": 0.0,
        "escalation_rate": 0.0,
        "latency_ms": 0.0,
        "latency_max_ms": 0.0,
    }
    from conftest import FakeClock

    service = AssistantService(retriever, clock=FakeClock([1.0, 1.0015, 2.0, 2.004]))
    entries = service.run_batch(
        [("Q-1", "Кто утверждает оплату подрядчика?"), ("Q-2", "Какая завтра погода?")]
    )
    assert [entry.latency_ms for entry in entries] == [1.5, 4.0]
    metrics = summarize_log(entries)
    assert metrics["latency_ms"] == 2.75
    assert metrics["latency_max_ms"] == 4.0
    assert metrics["auto_resolved_rate"] == 0.5


def test_log_entry_to_dict_keeps_strict_result_separate(retriever) -> None:
    entry = _service(retriever).ask("Q-01", "Кто утверждает оплату подрядчика?")
    payload = entry.to_dict()
    assert set(payload) == {"query_id", "query", "latency_ms", "result"}
    assert payload["query_id"] == "Q-01" and payload["query"] == "Кто утверждает оплату подрядчика?"
    assert payload["latency_ms"] >= 0.0
    assert validate_assistant_payload(payload["result"]) == []
    assert tuple(payload["result"]) == RESPONSE_FIELDS


def test_schema_file_matches_code_contract(root) -> None:
    schema = json.loads(
        (root / "schemas" / "assistant_response.schema.json").read_text(encoding="utf-8")
    )
    assert schema["$schema"] == "https://json-schema.org/draft/2020-12/schema"
    assert schema["type"] == "object"
    assert schema["additionalProperties"] is False
    assert tuple(schema["required"]) == RESPONSE_FIELDS
    assert tuple(schema["properties"]) == RESPONSE_FIELDS
    assert schema["properties"]["confidence"]["type"] == "number"
    assert schema["properties"]["confidence"]["minimum"] == 0
    assert schema["properties"]["confidence"]["maximum"] == 1
    assert schema["properties"]["escalate_to_human"]["type"] == "boolean"
    assert schema["properties"]["source_doc"]["type"] == ["string", "null"]


def _valid_payload() -> dict:
    return {
        "answer": "Ответ по регламенту.",
        "source_doc": "01_event_intake.md",
        "confidence": 0.87,
        "escalate_to_human": False,
        "reason": "Совпадение с разделом.",
    }


def test_valid_payload_and_escalated_null_source_are_accepted() -> None:
    assert validate_assistant_payload(_valid_payload()) == []
    assert (
        validate_assistant_payload(
            {**_valid_payload(), "source_doc": None, "escalate_to_human": True}
        )
        == []
    )


@pytest.mark.parametrize(
    "mutator",
    [
        lambda p: p.pop("answer"),
        lambda p: p.update(extra="запрещено"),
        lambda p: p.update(answer=""),
        lambda p: p.update(answer="   "),
        lambda p: p.update(answer=123),
        lambda p: p.update(reason=""),
        lambda p: p.update(reason=None),
        lambda p: p.update(source_doc=""),
        lambda p: p.update(source_doc="   "),
        lambda p: p.update(source_doc=5),
        lambda p: p.update(confidence=True),
        lambda p: p.update(confidence="0.5"),
        lambda p: p.update(confidence=-0.01),
        lambda p: p.update(confidence=1.01),
        lambda p: p.update(confidence=math.nan),
        lambda p: p.update(confidence=math.inf),
        lambda p: p.update(escalate_to_human="true"),
        lambda p: p.update(escalate_to_human=1),
        lambda p: p.update(escalate_to_human=None),
    ],
)
def test_invalid_payloads_are_rejected(mutator) -> None:
    payload = _valid_payload()
    mutator(payload)
    errors = validate_assistant_payload(payload)
    assert errors, payload
    assert all(isinstance(error, str) and error for error in errors)


def test_non_object_payload_is_rejected() -> None:
    assert validate_assistant_payload(None) == ["Ответ должен быть JSON-объектом"]
    assert validate_assistant_payload([]) == ["Ответ должен быть JSON-объектом"]
