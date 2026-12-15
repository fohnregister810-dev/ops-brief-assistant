"""Загрузка настроек live-интеграций из окружения или .env без утечки секретов."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path


class ConfigError(ValueError):
    """Отсутствуют или некорректно заданы параметры live-интеграций."""


def _clean(value: str | None) -> str | None:
    if value is None:
        return None
    stripped = value.strip()
    if len(stripped) >= 2 and stripped[0] == stripped[-1] and stripped[0] in {'"', "'"}:
        stripped = stripped[1:-1].strip()
    return stripped or None


def _parse_dotenv(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", maxsplit=1)
        key = key.strip()
        if key:
            values[key] = value.strip()
    return values


@dataclass(frozen=True, slots=True)
class AppConfig:
    llm_base_url: str | None = None
    llm_api_key: str | None = None
    llm_model: str | None = None
    telegram_bot_token: str | None = None
    telegram_chat_id: str | None = None
    google_sheets_id: str | None = None
    google_service_account_file: Path | None = None

    @property
    def has_llm(self) -> bool:
        return (
            self.llm_base_url is not None
            and self.llm_api_key is not None
            and self.llm_model is not None
        )

    @property
    def has_telegram(self) -> bool:
        return self.telegram_bot_token is not None and self.telegram_chat_id is not None

    @property
    def has_google_sheets(self) -> bool:
        return self.google_sheets_id is not None and self.google_service_account_file is not None

    def validate_llm(self) -> None:
        if not self.has_llm:
            raise ConfigError(
                "Для режима LLM задайте LLM_BASE_URL, LLM_API_KEY и LLM_MODEL в .env или окружении"
            )
        assert self.llm_base_url is not None
        if not self.llm_base_url.startswith(("https://", "http://")):
            raise ConfigError("LLM_BASE_URL должен начинаться с https:// или http://")

    def validate_telegram(self) -> None:
        if not self.has_telegram:
            raise ConfigError(
                "Для отправки в Telegram задайте TELEGRAM_BOT_TOKEN и TELEGRAM_CHAT_ID"
            )

    def masked_summary(self) -> dict[str, str]:
        return {
            "llm": "configured" if self.has_llm else "disabled",
            "telegram": "configured" if self.has_telegram else "disabled",
            "google_sheets": "configured" if self.has_google_sheets else "disabled",
        }


def load_config(
    *,
    env_file: Path | None = None,
    environ: Mapping[str, str] | None = None,
) -> AppConfig:
    """Считать конфигурацию: сначала .env (если существует), затем переменные окружения."""
    merged: dict[str, str] = {}
    if env_file is not None and Path(env_file).exists():
        merged.update(_parse_dotenv(Path(env_file)))
    active_env = environ if environ is not None else os.environ
    for key in (
        "LLM_BASE_URL",
        "LLM_API_KEY",
        "LLM_MODEL",
        "TELEGRAM_BOT_TOKEN",
        "TELEGRAM_CHAT_ID",
        "GOOGLE_SHEETS_ID",
        "GOOGLE_SERVICE_ACCOUNT_FILE",
    ):
        if key in active_env:
            merged[key] = active_env[key]

    sa_raw = _clean(merged.get("GOOGLE_SERVICE_ACCOUNT_FILE"))
    return AppConfig(
        llm_base_url=_clean(merged.get("LLM_BASE_URL")),
        llm_api_key=_clean(merged.get("LLM_API_KEY")),
        llm_model=_clean(merged.get("LLM_MODEL")),
        telegram_bot_token=_clean(merged.get("TELEGRAM_BOT_TOKEN")),
        telegram_chat_id=_clean(merged.get("TELEGRAM_CHAT_ID")),
        google_sheets_id=_clean(merged.get("GOOGLE_SHEETS_ID")),
        google_service_account_file=Path(sa_raw) if sa_raw is not None else None,
    )
