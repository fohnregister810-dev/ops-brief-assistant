from __future__ import annotations

import pytest

from ops_brief_assistant.knowledge import (
    KnowledgeBaseError,
    KnowledgeRetriever,
    load_knowledge_base,
    normalize_text,
    parse_knowledge_markdown,
    stem_word,
    tokenize,
)


@pytest.fixture
def retriever(root) -> KnowledgeRetriever:
    return KnowledgeRetriever(load_knowledge_base(root / "knowledge_base"))


def test_knowledge_base_loads_six_docs_eleven_sections(root) -> None:
    chunks = load_knowledge_base(root / "knowledge_base")
    assert len(chunks) == 11
    assert {chunk.source_doc for chunk in chunks} == {
        "01_event_intake.md",
        "02_venue_and_timing.md",
        "03_guest_lists.md",
        "04_contracts_and_payments.md",
        "05_access_and_equipment.md",
        "06_incidents.md",
    }
    assert all(chunk.doc_title and chunk.heading and chunk.body for chunk in chunks)
    first = chunks[0]
    assert first.source_doc == "01_event_intake.md"
    assert first.doc_title == "Приём заявки на мероприятие"
    assert first.heading == "Какие данные нужны для новой заявки"
    assert "оформить новую заявку" in first.body


def test_markdown_parser_ignores_preamble_and_keeps_multiline_body() -> None:
    text = (
        "# Документ\n\n> Вводная цитата\n\n## Первый раздел\n\n"
        "Строка один.\nСтрока два.\n\n## Второй\n\nТекст.\n"
    )
    chunks = parse_knowledge_markdown(text, "custom.md")
    assert len(chunks) == 2
    assert chunks[0].doc_id == "custom"
    assert chunks[0].heading == "Первый раздел"
    assert chunks[0].body == "Строка один.\nСтрока два."
    assert chunks[1].heading == "Второй" and chunks[1].doc_id == "custom"


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("## Раздел\n\nТекст", "заголовок документа"),
        ("# Документ\n\nБез разделов", "ни одного раздела"),
        ("# Документ\n\n## \n\nТекст", "пустой заголовок"),
        ("# Документ\n\n## Раздел\n\n", "пустой раздел"),
    ],
)
def test_parser_reports_malformed_docs(text: str, message: str) -> None:
    with pytest.raises(KnowledgeBaseError, match=message):
        parse_knowledge_markdown(text, "bad.md")


def test_loader_reports_missing_or_empty_directory(tmp_path) -> None:
    with pytest.raises(KnowledgeBaseError, match="не найден"):
        load_knowledge_base(tmp_path / "missing")
    with pytest.raises(KnowledgeBaseError, match="нет .md"):
        load_knowledge_base(tmp_path)


def test_normalize_and_stem_group_common_forms() -> None:
    assert normalize_text("Ёжик В Тумане") == "ежик в тумане"
    for group in (
        ["площадка", "площадку", "площадки", "площадке"],
        ["заявка", "заявку", "заявки"],
        ["оплата", "оплату", "оплаты"],
        ["подрядчик", "подрядчика", "подрядчику"],
    ):
        stems = {stem_word(word) for word in group}
        assert len(stems) == 1, stems
    assert stem_word("ит") == "ит"
    assert stem_word("2026") == "2026"


def test_tokenize_removes_stopwords_and_normalizes() -> None:
    tokens = tokenize("Какая завтра погода?")
    assert tokens == ["завтр", "погод"]
    assert tokenize("Когда же это будет?") == ["буд"]
    assert tokenize("   ...  ") == []
    tokens = tokenize("Площадку согласуют за 7 календарных дней")
    assert tokens == ["площадк", "соглас", "календарн", "дней"]
    assert "за" not in tokens


@pytest.mark.parametrize(
    ("query", "doc", "heading"),
    [
        (
            "Какие данные нужны, чтобы оформить новую заявку?",
            "01_event_intake.md",
            "Какие данные нужны для новой заявки",
        ),
        (
            "За сколько дней согласуется площадка?",
            "02_venue_and_timing.md",
            "За сколько дней согласуется площадка",
        ),
        (
            "Когда закрывается гостевой список?",
            "03_guest_lists.md",
            "Когда закрывается гостевой список",
        ),
        (
            "Когда направляется счёт подрядчику?",
            "04_contracts_and_payments.md",
            "Когда направляется счёт подрядчику",
        ),
        (
            "Кто утверждает оплату подрядчика?",
            "04_contracts_and_payments.md",
            "Кто утверждает оплату подрядчика",
        ),
        (
            "Когда монтажная группа получает доступ на площадку?",
            "05_access_and_equipment.md",
            "Когда монтажная группа получает доступ",
        ),
        (
            "Что нужно для провоза оборудования?",
            "05_access_and_equipment.md",
            "Что нужно для провоза оборудования",
        ),
        (
            "Как изменить время начала мероприятия?",
            "02_venue_and_timing.md",
            "Как изменить время начала мероприятия",
        ),
        ("Что указать в гостевом списке?", "03_guest_lists.md", "Что указать в гостевом списке"),
        (
            "Когда заявка считается принятой?",
            "01_event_intake.md",
            "Когда заявка считается принятой",
        ),
    ],
)
def test_bm25_finds_correct_section(retriever, query: str, doc: str, heading: str) -> None:
    outcome = retriever.search(query)
    assert outcome.hits
    top = outcome.hits[0]
    assert top.chunk.source_doc == doc
    assert top.chunk.heading == heading
    assert outcome.coverage >= 0.75
    assert outcome.confidence >= 0.55
    assert outcome.hits == tuple(
        sorted(outcome.hits, key=lambda hit: (-hit.score, hit.chunk.source_doc, hit.chunk.heading))
    )


def test_out_of_domain_query_has_zero_confidence(retriever) -> None:
    outcome = retriever.search("Какая завтра погода?")
    assert outcome.hits == ()
    assert outcome.confidence == 0.0
    assert outcome.coverage == 0.0
    assert outcome.margin == 0.0
    assert "погод" in outcome.query_terms


def test_stopwords_only_query_has_no_terms(retriever) -> None:
    outcome = retriever.search("Что и когда?")
    assert outcome.query_terms == ()
    assert outcome.hits == () and outcome.confidence == 0.0


def test_top_k_limits_hits_and_validates(retriever) -> None:
    assert len(retriever.search("оплата подрядчика", top_k=1).hits) <= 1
    assert len(retriever.search("оплата подрядчика", top_k=2).hits) <= 2
    with pytest.raises(ValueError):
        retriever.search("оплата", top_k=0)


def test_retriever_validates_chunks_and_parameters(retriever) -> None:
    with pytest.raises(KnowledgeBaseError):
        KnowledgeRetriever(())
    with pytest.raises(ValueError):
        KnowledgeRetriever(retriever.chunks, k1=-1)
    with pytest.raises(ValueError):
        KnowledgeRetriever(retriever.chunks, b=1.1)


def test_unreadable_utf8_is_reported(tmp_path) -> None:
    (tmp_path / "broken.md").write_bytes(b"\xff\xfe\x00 not utf8")
    with pytest.raises(KnowledgeBaseError):
        load_knowledge_base(tmp_path)
