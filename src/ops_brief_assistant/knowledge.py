"""Локальная база знаний и лексический BM25-ретривер без внешних сервисов."""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

_WORD_RE = re.compile(r"[a-zа-я0-9]+")

_STOPWORDS = frozenset(
    (
        "а без бы был была были было быть в вам вас ведь во вот все всего всех вы где да даже "
        "для до его ее ей ему если есть еще же за здесь и из или им их к как какая какие каким "
        "каких какой каком когда кто куда ли меня мне много может можно мой мы на над нам нас не "
        "него нее ней нельзя нет ни ним них но ну о об один она они опять от перед по под после "
        "потом при про раз с сам свое свою себе себя со совсем так также такая такие такое такой "
        "там тебя тем теперь то тогда того тоже той только том тот тут ты уже у чего чем что "
        "чтоб чтобы эта эти это этого этой этом этот эту я"
    ).split()
)

_SUFFIXES = tuple(
    sorted(
        {
            "иями",
            "ями",
            "ами",
            "ого",
            "его",
            "ому",
            "ему",
            "ыми",
            "ими",
            "уется",
            "уются",
            "ается",
            "аются",
            "яется",
            "яются",
            "ировать",
            "овать",
            "евать",
            "ать",
            "ять",
            "ить",
            "еть",
            "уть",
            "атся",
            "ятся",
            "ется",
            "ются",
            "ает",
            "ают",
            "ует",
            "уют",
            "еет",
            "еют",
            "ием",
            "иям",
            "иях",
            "ию",
            "ия",
            "ий",
            "ый",
            "ой",
            "ая",
            "яя",
            "ое",
            "ее",
            "ые",
            "ие",
            "ую",
            "юю",
            "ов",
            "ев",
            "ам",
            "ям",
            "ах",
            "ях",
            "ом",
            "ем",
            "ою",
            "ею",
            "им",
            "ым",
            "их",
            "ых",
            "ла",
            "ло",
            "ли",
            "ть",
            "ти",
            "ит",
            "ят",
            "ут",
            "ют",
            "ет",
            "а",
            "я",
            "ы",
            "и",
            "е",
            "о",
            "у",
            "ю",
            "ь",
        },
        key=len,
        reverse=True,
    )
)


class KnowledgeBaseError(ValueError):
    """База знаний отсутствует или содержит некорректный документ."""


def normalize_text(text: str) -> str:
    return text.lower().replace("ё", "е")


def stem_word(word: str) -> str:
    """Лёгкий стеммер: снимает частое русское окончание, сохраняя основу слова."""
    if len(word) <= 3 or word.isdigit():
        return word
    for suffix in _SUFFIXES:
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            return word[: -len(suffix)]
    return word


def tokenize(text: str) -> list[str]:
    normalized = normalize_text(text)
    result: list[str] = []
    for raw in _WORD_RE.findall(normalized):
        if len(raw) < 2 or raw in _STOPWORDS:
            continue
        stemmed = stem_word(raw)
        if stemmed:
            result.append(stemmed)
    return result


@dataclass(frozen=True, slots=True)
class KnowledgeChunk:
    doc_id: str
    doc_title: str
    heading: str
    body: str
    source_doc: str


@dataclass(frozen=True, slots=True)
class ScoredChunk:
    chunk: KnowledgeChunk
    score: float


@dataclass(frozen=True, slots=True)
class RetrievalOutcome:
    query_terms: tuple[str, ...]
    hits: tuple[ScoredChunk, ...]
    confidence: float
    coverage: float
    margin: float


def parse_knowledge_markdown(text: str, source_doc: str) -> tuple[KnowledgeChunk, ...]:
    """Разбить документ на разделы ##; заголовок # задаёт название документа."""
    lines = text.splitlines()
    doc_title: str | None = None
    doc_id = Path(source_doc).stem
    sections: list[tuple[str, list[str]]] = []
    current_heading: str | None = None
    current_lines: list[str] = []
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("# ") and doc_title is None and current_heading is None:
            doc_title = stripped[2:].strip()
        elif stripped == "##" or stripped.startswith("## "):
            if current_heading is not None:
                sections.append((current_heading, current_lines))
            current_heading = stripped[3:].strip()
            current_lines = []
        elif current_heading is not None:
            current_lines.append(line)
    if current_heading is not None:
        sections.append((current_heading, current_lines))
    if not doc_title:
        raise KnowledgeBaseError(f"{source_doc}: не найден заголовок документа # …")
    if not sections:
        raise KnowledgeBaseError(f"{source_doc}: не найдено ни одного раздела ## …")
    chunks: list[KnowledgeChunk] = []
    for heading, body_lines in sections:
        body = "\n".join(body_lines).strip()
        if not heading:
            raise KnowledgeBaseError(f"{source_doc}: пустой заголовок раздела")
        if not body:
            raise KnowledgeBaseError(f"{source_doc}: пустой раздел «{heading}»")
        chunks.append(
            KnowledgeChunk(
                doc_id=doc_id,
                doc_title=doc_title,
                heading=heading,
                body=body,
                source_doc=source_doc,
            )
        )
    return tuple(chunks)


def load_knowledge_base(directory: Path) -> tuple[KnowledgeChunk, ...]:
    folder = Path(directory)
    if not folder.is_dir():
        raise KnowledgeBaseError(f"Каталог базы знаний не найден: {folder}")
    paths = sorted(folder.glob("*.md"))
    if not paths:
        raise KnowledgeBaseError(f"В каталоге базы знаний нет .md документов: {folder}")
    chunks: list[KnowledgeChunk] = []
    for path in paths:
        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeError) as exc:
            raise KnowledgeBaseError(f"Не удалось прочитать {path.name}: {exc}") from exc
        chunks.extend(parse_knowledge_markdown(text, path.name))
    return tuple(chunks)


class KnowledgeRetriever:
    """BM25 по разделам регламентов. Уверенность — эвристика, а не вероятность LLM."""

    def __init__(
        self, chunks: tuple[KnowledgeChunk, ...], *, k1: float = 1.5, b: float = 0.75
    ) -> None:
        if not chunks:
            raise KnowledgeBaseError("Для поиска нужен хотя бы один раздел базы знаний")
        if k1 < 0 or not 0 <= b <= 1:
            raise ValueError("Некорректные параметры BM25")
        self.chunks = chunks
        self.k1 = k1
        self.b = b
        self._term_frequencies: list[Counter[str]] = []
        self._lengths: list[int] = []
        self._document_frequency: Counter[str] = Counter()
        for chunk in chunks:
            tokens = tokenize(f"{chunk.doc_title} {chunk.heading} {chunk.body}")
            frequencies = Counter(tokens)
            self._term_frequencies.append(frequencies)
            self._lengths.append(len(tokens))
            self._document_frequency.update(frequencies.keys())
        self._average_length = sum(self._lengths) / len(self._lengths)

    def _idf(self, term: str) -> float:
        total = len(self.chunks)
        frequency = self._document_frequency.get(term, 0)
        return math.log(1.0 + (total - frequency + 0.5) / (frequency + 0.5))

    def _score(self, index: int, query_terms: tuple[str, ...]) -> float:
        frequencies = self._term_frequencies[index]
        length = self._lengths[index]
        score = 0.0
        for term in query_terms:
            frequency = frequencies.get(term, 0)
            if frequency == 0:
                continue
            denominator = frequency + self.k1 * (
                1 - self.b + self.b * length / self._average_length
            )
            score += self._idf(term) * frequency * (self.k1 + 1) / denominator
        return score

    def search(self, query: str, top_k: int = 3) -> RetrievalOutcome:
        if top_k < 1:
            raise ValueError("top_k должен быть >= 1")
        query_terms = tuple(dict.fromkeys(tokenize(query)))
        if not query_terms:
            return RetrievalOutcome(
                query_terms=(), hits=(), confidence=0.0, coverage=0.0, margin=0.0
            )
        scored = [
            ScoredChunk(chunk=chunk, score=self._score(index, query_terms))
            for index, chunk in enumerate(self.chunks)
        ]
        scored = [hit for hit in scored if hit.score > 0]
        scored.sort(key=lambda hit: (-hit.score, hit.chunk.source_doc, hit.chunk.heading))
        if not scored:
            return RetrievalOutcome(
                query_terms=query_terms, hits=(), confidence=0.0, coverage=0.0, margin=0.0
            )
        matched = sum(1 for term in query_terms if self._document_frequency.get(term, 0) > 0)
        coverage = matched / len(query_terms)
        top_score = scored[0].score
        second_score = scored[1].score if len(scored) > 1 else 0.0
        margin = max(0.0, (top_score - second_score) / top_score) if top_score > 0 else 0.0
        confidence = coverage * (0.70 + 0.30 * margin)
        return RetrievalOutcome(
            query_terms=query_terms,
            hits=tuple(scored[:top_k]),
            confidence=confidence,
            coverage=coverage,
            margin=margin,
        )
