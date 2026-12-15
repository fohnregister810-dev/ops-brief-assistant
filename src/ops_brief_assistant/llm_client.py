"""OpenAI-совместимый LLM-адаптер поверх локального ретривера со строгой валидацией и фоллбэком."""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from .assistant import (
    DEFAULT_MIN_CONFIDENCE,
    AssistantAnswer,
    AssistantService,
    detect_sensitive,
    validate_assistant_payload,
)
from .knowledge import KnowledgeRetriever, ScoredChunk

HttpTransport = Callable[[str, dict[str, str], dict[str, object], float], tuple[int, str]]


class LLMClientError(RuntimeError):
    """Ошибка обращения к OpenAI-совместимому API."""


def _default_transport(
    url: str, headers: dict[str, str], payload: dict[str, object], timeout: float
) -> tuple[int, str]:
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    request = urllib.request.Request(url, data=data, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status, response.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace") if exc.fp is not None else ""
        return exc.code, body
    except urllib.error.URLError as exc:
        raise LLMClientError(f"LLM сетевой сбой: {exc.reason}") from exc


def _build_prompt(query: str, hits: Sequence[ScoredChunk]) -> list[dict[str, str]]:
    context_blocks = [
        f"[Документ: {hit.chunk.source_doc} | Раздел: {hit.chunk.heading}]\n{hit.chunk.body}"
        for hit in hits
    ]
    system = (
        "Ты операционный ассистент по регламентам мероприятий. Отвечай ТОЛЬКО на основе "
        "переданных фрагментов базы знаний. Верни строго JSON-объект с ровно 5 полями: "
        '{"answer": str, "source_doc": str|null, "confidence": float 0..1, '
        '"escalate_to_human": bool, "reason": str}. '
        "Если ответа в фрагментах нет — ставь escalate_to_human=true и source_doc=null."
    )
    user = f"Вопрос: {query}\n\nФрагменты регламентов:\n\n" + "\n\n---\n\n".join(context_blocks)
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


@dataclass(frozen=True, slots=True)
class OpenAICompatibleLLMClient:
    """Минимальный клиент /chat/completions с повтором 429/5xx и без утечки ключа."""

    base_url: str
    api_key: str
    model: str
    timeout: float = 20.0
    max_attempts: int = 2
    transport: HttpTransport = _default_transport
    sleep: Callable[[float], None] = time.sleep

    def complete_json(self, query: str, hits: Sequence[ScoredChunk]) -> dict[str, object]:
        endpoint = self.base_url.rstrip("/")
        if not endpoint.endswith("/chat/completions"):
            endpoint = f"{endpoint}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload: dict[str, object] = {
            "model": self.model,
            "temperature": 0.0,
            "response_format": {"type": "json_object"},
            "messages": _build_prompt(query, hits),
        }
        last_error: str | None = None
        for attempt in range(1, self.max_attempts + 1):
            status, body = self.transport(endpoint, headers, payload, self.timeout)
            if status == 429 or status >= 500:
                last_error = f"LLM временный ответ HTTP {status}"
                if attempt < self.max_attempts:
                    self.sleep(0.5 * attempt)
                    continue
                raise LLMClientError(last_error)
            if status >= 400:
                raise LLMClientError(f"LLM постоянная ошибка HTTP {status}")
            try:
                envelope = json.loads(body)
                content = envelope["choices"][0]["message"]["content"]
                parsed = json.loads(content)
            except (ValueError, KeyError, IndexError, TypeError) as exc:
                raise LLMClientError("LLM вернул некорректный JSON-ответ") from exc
            if not isinstance(parsed, dict):
                raise LLMClientError("LLM ответ должен быть JSON-объектом")
            return parsed
        raise LLMClientError(last_error or "LLM не ответил")


class HybridAssistantService(AssistantService):
    """Сначала жёсткие guardrails и BM25, затем LLM с проверкой схемы и безопасным фоллбэком."""

    def __init__(
        self,
        retriever: KnowledgeRetriever,
        llm_client: OpenAICompatibleLLMClient | None = None,
        *,
        min_confidence: float = DEFAULT_MIN_CONFIDENCE,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        super().__init__(retriever, min_confidence=min_confidence, clock=clock)
        self.llm_client = llm_client

    def answer(self, query: str) -> AssistantAnswer:
        # Политика безопасности и пороги уверенности всегда проверяются до вызова LLM.
        base_answer = super().answer(query)
        if self.llm_client is None or base_answer.escalate_to_human or detect_sensitive(query):
            return base_answer

        outcome = self.retriever.search(query, top_k=3)
        allowed_sources = {hit.chunk.source_doc for hit in outcome.hits}
        try:
            raw = self.llm_client.complete_json(query, outcome.hits)
        except LLMClientError as exc:
            return AssistantAnswer(
                answer=base_answer.answer,
                source_doc=base_answer.source_doc,
                confidence=base_answer.confidence,
                escalate_to_human=base_answer.escalate_to_human,
                reason=f"{base_answer.reason} (LLM-фоллбэк: {exc})",
            )

        errors = validate_assistant_payload(raw)
        source_doc = raw.get("source_doc")
        escalate = raw.get("escalate_to_human")
        if errors or (escalate is False and source_doc not in allowed_sources):
            return AssistantAnswer(
                answer=base_answer.answer,
                source_doc=base_answer.source_doc,
                confidence=base_answer.confidence,
                escalate_to_human=base_answer.escalate_to_human,
                reason=f"{base_answer.reason} (LLM-фоллбэк: ответ не прошёл строгую валидацию)",
            )

        return AssistantAnswer(
            answer=str(raw["answer"]).strip(),
            source_doc=None if escalate else str(source_doc),
            confidence=round(float(raw["confidence"]), 2),  # type: ignore[arg-type]
            escalate_to_human=bool(escalate),
            reason=str(raw["reason"]).strip(),
        )
