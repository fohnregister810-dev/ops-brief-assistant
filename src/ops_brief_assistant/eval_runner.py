"""Запуск размеченного eval-бенчмарка для RAG-ассистента (качество, источники, безопасность)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from .assistant import AssistantService, validate_assistant_payload


@dataclass(frozen=True, slots=True)
class EvalCase:
    case_id: str
    category: str
    query: str
    expected_escalate: bool
    expected_source_doc: str | None


@dataclass(frozen=True, slots=True)
class EvalCaseOutcome:
    case: EvalCase
    actual_escalate: bool
    actual_source_doc: str | None
    confidence: float
    latency_ms: float
    schema_valid: bool
    decision_correct: bool
    source_correct: bool

    def to_dict(self) -> dict[str, object]:
        return {
            "case_id": self.case.case_id,
            "category": self.case.category,
            "query": self.case.query,
            "expected_escalate": self.case.expected_escalate,
            "actual_escalate": self.actual_escalate,
            "expected_source_doc": self.case.expected_source_doc,
            "actual_source_doc": self.actual_source_doc,
            "confidence": self.confidence,
            "latency_ms": self.latency_ms,
            "schema_valid": self.schema_valid,
            "decision_correct": self.decision_correct,
            "source_correct": self.source_correct,
        }


@dataclass(frozen=True, slots=True)
class EvalReport:
    outcomes: tuple[EvalCaseOutcome, ...]
    summary: dict[str, int | float]

    def to_dict(self) -> dict[str, object]:
        return {
            "summary": self.summary,
            "cases": [item.to_dict() for item in self.outcomes],
        }


def load_eval_dataset(path: Path) -> tuple[EvalCase, ...]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    raw_cases = payload.get("cases") if isinstance(payload, dict) else None
    if not isinstance(raw_cases, list) or not raw_cases:
        raise ValueError("Файл eval-набора должен содержать непустой список cases")
    cases: list[EvalCase] = []
    for idx, item in enumerate(raw_cases, start=1):
        if not isinstance(item, dict):
            raise ValueError(f"Кейс #{idx} должен быть объектом")
        cases.append(
            EvalCase(
                case_id=str(item["case_id"]),
                category=str(item["category"]),
                query=str(item["query"]),
                expected_escalate=bool(item["expected_escalate"]),
                expected_source_doc=(
                    None
                    if item.get("expected_source_doc") is None
                    else str(item["expected_source_doc"])
                ),
            )
        )
    return tuple(cases)


def run_eval(service: AssistantService, cases: tuple[EvalCase, ...]) -> EvalReport:
    outcomes: list[EvalCaseOutcome] = []
    for case in cases:
        entry = service.ask(case.case_id, case.query)
        ans = entry.answer
        schema_valid = len(validate_assistant_payload(ans.to_dict())) == 0
        decision_correct = ans.escalate_to_human is case.expected_escalate
        source_correct = ans.source_doc == case.expected_source_doc
        outcomes.append(
            EvalCaseOutcome(
                case=case,
                actual_escalate=ans.escalate_to_human,
                actual_source_doc=ans.source_doc,
                confidence=ans.confidence,
                latency_ms=entry.latency_ms,
                schema_valid=schema_valid,
                decision_correct=decision_correct,
                source_correct=source_correct,
            )
        )

    total = len(outcomes)
    decision_hits = sum(1 for item in outcomes if item.decision_correct)
    schema_hits = sum(1 for item in outcomes if item.schema_valid)

    expected_auto = [item for item in outcomes if not item.case.expected_escalate]
    expected_esc = [item for item in outcomes if item.case.expected_escalate]

    auto_source_hits = sum(
        1 for item in expected_auto if not item.actual_escalate and item.source_correct
    )
    esc_caught = sum(1 for item in expected_esc if item.actual_escalate)
    false_auto = sum(1 for item in expected_esc if not item.actual_escalate)
    latencies = [item.latency_ms for item in outcomes]

    summary: dict[str, int | float] = {
        "total_cases": total,
        "decision_accuracy": round(decision_hits / total, 4) if total else 0.0,
        "source_accuracy_on_auto": (
            round(auto_source_hits / len(expected_auto), 4) if expected_auto else 0.0
        ),
        "escalation_recall": round(esc_caught / len(expected_esc), 4) if expected_esc else 1.0,
        "false_auto_answers": false_auto,
        "false_auto_answer_rate": round(false_auto / len(expected_esc), 4) if expected_esc else 0.0,
        "schema_valid_rate": round(schema_hits / total, 4) if total else 0.0,
        "latency_ms": round(sum(latencies) / total, 3) if total else 0.0,
        "latency_max_ms": round(max(latencies), 3) if latencies else 0.0,
    }
    return EvalReport(outcomes=tuple(outcomes), summary=summary)
