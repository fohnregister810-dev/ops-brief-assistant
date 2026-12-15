"""Командная строка ops-brief-assistant: --demo, --ask, --prev/--curr, --eval, --serve, --mcp."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from datetime import date
from pathlib import Path
from typing import TextIO

from .api_server import create_server
from .assistant import AssistantService
from .brief import (
    format_telegram_digest,
    render_brief_html,
    render_brief_markdown,
    schedule_changes_payload,
)
from .config import ConfigError, load_config
from .eval_runner import load_eval_dataset, run_eval
from .integrations import IntegrationError, TelegramBotNotifier
from .knowledge import KnowledgeRetriever, load_knowledge_base
from .llm_client import HybridAssistantService, OpenAICompatibleLLMClient
from .mcp_server import OpsBriefMCPServer
from .notifier import DemoTelegramNotifier
from .pipeline import PROJECT_ROOT, run_demo, write_json_atomic, write_text_atomic
from .schedule import (
    ScheduleError,
    ScheduleSnapshot,
    diff_snapshots,
    load_snapshot_json,
    read_schedule_xlsx,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python main.py",
        description=(
            "Ops Brief Assistant: дифф расписаний (JSON/Excel), Markdown/HTML-брифы, "
            "RAG-ассистент с эскалацией, HTTP API для n8n, eval-бенчмарк и MCP-сервер."
        ),
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="запустить полный офлайн-сценарий на синтетических данных",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("output/demo"),
        help="каталог брифов и JSON-артефактов (по умолчанию output/demo)",
    )
    parser.add_argument(
        "--ask",
        metavar="ВОПРОС",
        help=("задать один вопрос ассистенту и напечатать строгий JSON; файлы не создаются"),
    )
    parser.add_argument(
        "--prev",
        type=Path,
        metavar="PATH",
        help="предыдущий снимок расписания (.json или .xlsx) для локального диффа",
    )
    parser.add_argument(
        "--curr",
        type=Path,
        metavar="PATH",
        help="текущий снимок расписания (.json или .xlsx) для локального диффа",
    )
    parser.add_argument(
        "--as-of",
        metavar="YYYY-MM-DD",
        help="дата формирования брифа (обязательна или по умолчанию сегодня для .xlsx)",
    )
    parser.add_argument(
        "--eval",
        action="store_true",
        help="прогнать расширенный eval-набор RAG (24 кейса) и вывести метрики качества",
    )
    parser.add_argument(
        "--serve",
        action="store_true",
        help="запустить HTTP API (/health, /ask, /diff), совместимый с n8n/workflow.json",
    )
    parser.add_argument("--host", default="127.0.0.1", help="адрес для --serve (127.0.0.1)")
    parser.add_argument("--port", type=int, default=8000, help="порт для --serve (8000)")
    parser.add_argument(
        "--mcp",
        action="store_true",
        help="запустить MCP-сервер (JSON-RPC 2.0 over stdio)",
    )
    parser.add_argument(
        "--use-llm",
        action="store_true",
        help="подключить OpenAI-совместимый LLM из .env (с жёсткими guardrails и фоллбэком)",
    )
    parser.add_argument(
        "--send-telegram",
        action="store_true",
        help="отправить сводку диффа через реальный Telegram Bot API (требуются ключи в .env)",
    )
    parser.add_argument(
        "--env-file",
        type=Path,
        default=Path(".env"),
        help="путь к .env для --use-llm / --send-telegram (в --demo не читается)",
    )
    return parser


def _configure_utf8_if_console() -> None:
    # В Windows перенаправленный stdout может быть cp1251; фиксируем UTF-8 для русского вывода.
    for standard_stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(standard_stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(encoding="utf-8")


def _load_snapshot_any(path: Path, fallback_date: date) -> ScheduleSnapshot:
    suffix = path.suffix.lower()
    if suffix == ".json":
        return load_snapshot_json(path)
    if suffix == ".xlsx":
        return ScheduleSnapshot(snapshot_date=fallback_date, events=read_schedule_xlsx(path))
    raise ScheduleError(f"Неподдерживаемый формат {path.name!r}: используйте .json или .xlsx")


def _build_assistant(use_llm: bool, env_file: Path) -> tuple[AssistantService, str]:
    chunks = load_knowledge_base(PROJECT_ROOT / "knowledge_base")
    retriever = KnowledgeRetriever(chunks)
    if not use_llm:
        return AssistantService(retriever), "extractive"
    config = load_config(env_file=env_file)
    config.validate_llm()
    assert (
        config.llm_base_url is not None
        and config.llm_api_key is not None
        and config.llm_model is not None
    )
    client = OpenAICompatibleLLMClient(
        base_url=config.llm_base_url,
        api_key=config.llm_api_key,
        model=config.llm_model,
    )
    return HybridAssistantService(retriever, client), "llm"


def main(
    argv: Sequence[str] | None = None,
    *,
    stream: TextIO | None = None,
    error_stream: TextIO | None = None,
) -> int:
    if argv is None:
        _configure_utf8_if_console()
    out = stream if stream is not None else sys.stdout
    err = error_stream if error_stream is not None else sys.stderr
    parser = build_parser()
    args = parser.parse_args(argv)

    has_diff_files = args.prev is not None or args.curr is not None
    if not (
        args.demo or args.eval or args.serve or args.mcp or has_diff_files or args.ask is not None
    ):
        parser.print_help(out)
        print(
            "Ошибка: в этой версии требуется --demo (или --prev/--curr, --eval, --serve, --mcp). "
            "Пример: python main.py --demo",
            file=err,
        )
        return 2

    if has_diff_files and (args.prev is None or args.curr is None):
        print("Ошибка: для сравнения файлов укажите оба флага --prev и --curr.", file=err)
        return 2

    if args.ask is not None:
        try:
            service, _ = _build_assistant(args.use_llm and not args.demo, args.env_file)
            answer = service.answer(args.ask)
        except (ConfigError, OSError, ValueError) as exc:
            print(f"Ошибка: {exc}", file=err)
            return 1
        print(json.dumps(answer.to_dict(), ensure_ascii=False, indent=2), file=out)
        return 0

    if args.eval:
        try:
            service, mode = _build_assistant(args.use_llm and not args.demo, args.env_file)
            cases = load_eval_dataset(PROJECT_ROOT / "demo_data" / "eval_dataset.json")
            report = run_eval(service, cases)
            summary = report.summary
            print(
                f"EVAL RAG ({mode}) | кейсов: {summary['total_cases']} | "
                f"точность решений: {float(summary['decision_accuracy']) * 100:.1f}% | "
                f"точность источников: {float(summary['source_accuracy_on_auto']) * 100:.1f}% | "
                f"перехват эскалаций: {float(summary['escalation_recall']) * 100:.1f}% | "
                f"ложных автоответов: {summary['false_auto_answers']} | "
                f"схема JSON: {float(summary['schema_valid_rate']) * 100:.1f}%",
                file=out,
            )
            eval_path = write_json_atomic(args.output_dir / "eval_report.json", report.to_dict())
            print(f"Отчёт eval JSON: {eval_path.resolve()}", file=out)
            return 0 if summary["false_auto_answers"] == 0 else 1
        except (ConfigError, OSError, ValueError) as exc:
            print(f"Ошибка: {exc}", file=err)
            return 1

    if args.mcp:
        try:
            service, _ = _build_assistant(args.use_llm, args.env_file)
            return OpsBriefMCPServer(service).serve_stdio()
        except (ConfigError, OSError, ValueError) as exc:
            print(f"Ошибка: {exc}", file=err)
            return 1

    if args.serve:
        try:
            service, mode = _build_assistant(args.use_llm, args.env_file)
            server = create_server(service, host=args.host, port=args.port, mode=mode)
            print(
                f"Ops Brief Assistant HTTP API ({mode}) слушает http://{args.host}:{args.port} "
                "(GET /health, POST /ask, POST /diff)",
                file=out,
                flush=True,
            )
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                pass
            finally:
                server.server_close()
            return 0
        except (ConfigError, OSError, ValueError) as exc:
            print(f"Ошибка: {exc}", file=err)
            return 1

    if has_diff_files:
        try:
            as_of = date.fromisoformat(args.as_of) if args.as_of else date.today()
            previous = _load_snapshot_any(args.prev, as_of)
            current = _load_snapshot_any(args.curr, as_of)
            delta = diff_snapshots(
                previous,
                current,
                as_of_date=date.fromisoformat(args.as_of) if args.as_of else current.snapshot_date,
            )
            day = delta.as_of_date.isoformat()
            changes_path = write_json_atomic(
                args.output_dir / f"schedule_changes_{day}.json", schedule_changes_payload(delta)
            )
            brief_md_path = write_text_atomic(
                args.output_dir / f"ops_brief_{day}.md", render_brief_markdown(delta)
            )
            brief_html_path = write_text_atomic(
                args.output_dir / f"ops_brief_{day}.html", render_brief_html(delta)
            )
            digest = format_telegram_digest(delta)
            if args.send_telegram:
                config = load_config(env_file=args.env_file)
                config.validate_telegram()
                assert config.telegram_bot_token is not None and config.telegram_chat_id is not None
                TelegramBotNotifier(config.telegram_bot_token, config.telegram_chat_id).send(digest)
                print("Сводка отправлена в Telegram.", file=out)
            else:
                DemoTelegramNotifier(out).send(digest)
            print(f"Markdown-бриф: {brief_md_path.resolve()}", file=out)
            print(f"HTML-бриф: {brief_html_path.resolve()}", file=out)
            print(f"Изменения JSON: {changes_path.resolve()}", file=out)
            return 0
        except (ConfigError, IntegrationError, OSError, ValueError) as exc:
            print(f"Ошибка: {exc}", file=err)
            return 1

    try:
        result = run_demo(args.output_dir, stream=out)
    except (OSError, ValueError) as exc:
        print(f"Ошибка: {exc}", file=err)
        return 1

    print("", file=out)
    print(f"Markdown-бриф: {result.brief_md_path.resolve()}", file=out)
    print(f"HTML-бриф: {result.brief_html_path.resolve()}", file=out)
    print(f"Изменения JSON: {result.changes_path.resolve()}", file=out)
    print(f"RAG-ответы JSON: {result.results_path.resolve()}", file=out)
    print(f"Метрики JSON: {result.metrics_path.resolve()}", file=out)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
