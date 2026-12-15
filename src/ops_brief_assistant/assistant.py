"""RAG-ассистент: извлекающий ответ по регламентам, строгий JSON, эскалация и метрики."""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from .knowledge import KnowledgeRetriever, normalize_text

RESPONSE_FIELDS = ("answer", "source_doc", "confidence", "escalate_to_human", "reason")
DEFAULT_MIN_CONFIDENCE = 0.55

_EMERGENCY_TERMS = (
    "пожар",
    "травм",
    "медицин",
    "скорая",
    "полиц",
    "угроз",
    "авари",
    "эвакуац",
    "отрав",
    "кровотеч",
    "без сознания",
)
_NONSTANDARD_TERMS = (
    "нестандарт",
    "исключен",
    "в обход",
    "без согласования",
    "после дедлайна",
    "после закрытия списк",
    "задним числом",
    "штраф",
    "претенз",
    "судебн",
    "компенсац",
    "скидк",
    "бесплатн",
    "в долг",
)

_EMERGENCY_ANSWER = (
    "Вопрос относится к безопасности, здоровью или аварийной ситуации. "
    "Немедленно свяжитесь с дежурным менеджером и экстренными службами; "
    "ассистент не даёт медицинских указаний."
)
_NONSTANDARD_ANSWER = (
    "Вопрос относится к нестандартным условиям или исключению из регламента. "
    "Автоматический ответ не применяется: передайте вопрос дежурному менеджеру."
)
_LOW_CONFIDENCE_ANSWER = "Не удалось надёжно найти ответ в базе знаний. Передаю вопрос оператору."


@dataclass(frozen=True, slots=True)
class AssistantAnswer:
    answer: str
    source_doc: str | None
    confidence: float
    escalate_to_human: bool
    reason: str

    def to_dict(self) -> dict[str, object]:
        return {
            "answer": self.answer,
            "source_doc": self.source_doc,
            "confidence": self.confidence,
            "escalate_to_human": self.escalate_to_human,
            "reason": self.reason,
        }


def validate_assistant_payload(payload: object) -> list[str]:
    """Проверить строгую схему ответа; вернуть список нарушений (пустой — валиден)."""
    if not isinstance(payload, dict):
        return ["Ответ должен быть JSON-объектом"]
    errors: list[str] = []
    keys = set(payload)
    expected = set(RESPONSE_FIELDS)
    missing = sorted(expected - keys)
    extra = sorted(keys - expected)
    if missing:
        errors.append("Нет обязательных полей: " + ", ".join(missing))
    if extra:
        errors.append("Лишние поля: " + ", ".join(str(item) for item in extra))
    for field in ("answer", "reason"):
        value = payload.get(field)
        if not isinstance(value, str) or not value.strip():
            errors.append(f"{field} должен быть непустой строкой")
    source = payload.get("source_doc")
    if source is not None and (not isinstance(source, str) or not source.strip()):
        errors.append("source_doc должен быть непустой строкой или null")
    confidence = payload.get("confidence")
    if (
        isinstance(confidence, bool)
        or not isinstance(confidence, (int, float))
        or not math.isfinite(float(confidence))
        or not 0.0 <= float(confidence) <= 1.0
    ):
        errors.append("confidence должен быть конечным числом от 0 до 1")
    if not isinstance(payload.get("escalate_to_human"), bool):
        errors.append("escalate_to_human должен быть boolean")
    return errors


def detect_sensitive(query: str) -> tuple[str, str] | None:
    """Вернуть категорию и триггер, если вопрос требует человека по политике безопасности."""
    normalized = normalize_text(query)
    for term in _EMERGENCY_TERMS:
        if term in normalized:
            return "emergency", term
    for term in _NONSTANDARD_TERMS:
        if term in normalized:
            return "nonstandard", term
    return None


@dataclass(frozen=True, slots=True)
class AssistantLogEntry:
    query_id: str
    query: str
    latency_ms: float
    answer: AssistantAnswer

    def to_dict(self) -> dict[str, object]:
        return {
            "query_id": self.query_id,
            "query": self.query,
            "latency_ms": self.latency_ms,
            "result": self.answer.to_dict(),
        }


class AssistantService:
    """Офлайн-генератор: ответ детерминированно извлекается из лучшего раздела регламента."""

    def __init__(
        self,
        retriever: KnowledgeRetriever,
        *,
        min_confidence: float = DEFAULT_MIN_CONFIDENCE,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        if not 0.0 <= min_confidence <= 1.0:
            raise ValueError("min_confidence должен быть от 0 до 1")
        self.retriever = retriever
        self.min_confidence = min_confidence
        self.clock = clock

    def answer(self, query: str) -> AssistantAnswer:
        outcome = self.retriever.search(query, top_k=3)
        confidence = round(min(1.0, max(0.0, outcome.confidence)), 2)
        sensitive = detect_sensitive(query)
        if sensitive is not None:
            category, term = sensitive
            if category == "emergency":
                answer = _EMERGENCY_ANSWER
                reason = f"Требуется эскалация: чувствительный запрос, триггер «{term}»."
            else:
                answer = _NONSTANDARD_ANSWER
                reason = f"Требуется эскалация: нестандартный запрос, триггер «{term}»."
            return AssistantAnswer(
                answer=answer,
                source_doc=None,
                confidence=confidence,
                escalate_to_human=True,
                reason=reason,
            )
        if not outcome.hits or not outcome.query_terms:
            reason = (
                "В запросе нет значимых слов для поиска по регламентам."
                if not outcome.query_terms
                else "Совпадений в базе знаний не найдено."
            )
            return AssistantAnswer(
                answer=_LOW_CONFIDENCE_ANSWER,
                source_doc=None,
                confidence=0.0,
                escalate_to_human=True,
                reason=reason,
            )
        if outcome.confidence < self.min_confidence:
            return AssistantAnswer(
                answer=_LOW_CONFIDENCE_ANSWER,
                source_doc=None,
                confidence=confidence,
                escalate_to_human=True,
                reason=(
                    f"Низкая уверенность {confidence:.2f} ниже порога {self.min_confidence:.2f}."
                ),
            )
        best = outcome.hits[0]
        chunk = best.chunk
        return AssistantAnswer(
            answer=chunk.body,
            source_doc=chunk.source_doc,
            confidence=confidence,
            escalate_to_human=False,
            reason=(
                f"Надёжное совпадение с разделом «{chunk.heading}» документа «{chunk.doc_title}»; "
                f"уверенность {confidence:.2f} не ниже порога {self.min_confidence:.2f}."
            ),
        )

    def ask(self, query_id: str, query: str) -> AssistantLogEntry:
        started = self.clock()
        answer = self.answer(query)
        latency_ms = round(max(0.0, (self.clock() - started) * 1000.0), 3)
        return AssistantLogEntry(
            query_id=query_id, query=query, latency_ms=latency_ms, answer=answer
        )

    def run_batch(self, queries: Sequence[tuple[str, str]]) -> list[AssistantLogEntry]:
        return [self.ask(query_id, query) for query_id, query in queries]


def summarize_log(entries: Sequence[AssistantLogEntry]) -> dict[str, int | float]:
    """Агрегированные метрики; latency_ms — средняя задержка, максимум — отдельным полем."""
    total = len(entries)
    if total == 0:
        return {
            "total_queries": 0,
            "auto_resolved": 0,
            "escalated": 0,
            "auto_resolved_rate": 0.0,
            "escalation_rate": 0.0,
            "latency_ms": 0.0,
            "latency_max_ms": 0.0,
        }
    escalated = sum(1 for entry in entries if entry.answer.escalate_to_human)
    auto_resolved = total - escalated
    latencies = [entry.latency_ms for entry in entries]
    return {
        "total_queries": total,
        "auto_resolved": auto_resolved,
        "escalated": escalated,
        "auto_resolved_rate": round(auto_resolved / total, 4),
        "escalation_rate": round(escalated / total, 4),
        "latency_ms": round(sum(latencies) / total, 3),
        "latency_max_ms": round(max(latencies), 3),
    }
